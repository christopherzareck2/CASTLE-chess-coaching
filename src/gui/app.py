"""CASTLE browser GUI: player profiles, drag-and-drop chess (chessboard.js), Stockfish, PGN save."""

from __future__ import annotations

import threading
import logging
import math
import random
from datetime import datetime, timezone
from pathlib import Path
from textwrap import dedent
from typing import Any

import chess
import chess.engine
import chess.pgn
import yaml
from fastapi import Request
from fastapi.responses import HTMLResponse, JSONResponse
from nicegui import app, ui, run as nicegui_run

from utils.players import (
    PlayerInfo,
    count_pgns,
    create_player,
    list_players,
    repo_root_from_here,
    resolve_player,
    save_game_pgn,
)

_original_nicegui_setup = nicegui_run.setup
_original_nicegui_tear_down = nicegui_run.tear_down


def _nicegui_setup_no_process_pool() -> None:
    """Avoid ProcessPoolExecutor on platforms where it's not permitted.

    NiceGUI calls ``nicegui.run.setup()`` during startup to create a process pool used by
    ``run.cpu_bound``. On some macOS configurations this can raise ``PermissionError``.
    For CASTLE we don't rely on ``run.cpu_bound``, so we fall back to a thread pool to
    keep the GUI usable in native-window mode.
    """
    try:
        nicegui_run.process_pool = nicegui_run.ProcessPoolExecutor()
    except Exception as e:  # pragma: no cover
        logging.warning("NiceGUI process pool unavailable; disabling cpu_bound pool: %r", e)
        nicegui_run.process_pool = None


def _nicegui_tear_down_safe() -> None:
    """Be robust if NiceGUI couldn't start its process pool."""
    try:
        _original_nicegui_tear_down()
    except Exception as e:  # pragma: no cover
        logging.warning("NiceGUI teardown skipped due to: %r", e)


# Monkeypatch NiceGUI startup to be robust on macOS.
nicegui_run.setup = _nicegui_setup_no_process_pool
nicegui_run.tear_down = _nicegui_tear_down_safe


def _load_config(repo_root: Path) -> dict[str, Any]:
    cfg_path = repo_root / "config" / "settings.yaml"
    with open(cfg_path, encoding="utf-8") as f:
        return yaml.safe_load(f)


def _result_string(board: chess.Board) -> str | None:
    if board.is_checkmate():
        return "0-1" if board.turn == chess.WHITE else "1-0"
    if board.is_stalemate() or board.is_insufficient_material():
        return "1/2-1/2"
    if board.is_seventyfive_moves() or board.is_fivefold_repetition():
        return "1/2-1/2"
    return None


def _build_pgn(
    board: chess.Board,
    white_name: str,
    black_name: str,
    result: str,
) -> str:
    game = chess.pgn.Game()
    game.headers["Event"] = "CASTLE GUI"
    game.headers["Site"] = "Local"
    game.headers["Date"] = datetime.now(timezone.utc).strftime("%Y.%m.%d")
    game.headers["White"] = white_name
    game.headers["Black"] = black_name
    game.headers["Result"] = result
    node = game
    for move in board.move_stack:
        node = node.add_variation(move)
    return str(game)


def _parse_uci(board: chess.Board, uci: str) -> chess.Move | None:
    try:
        m = chess.Move.from_uci(uci)
        if m in board.legal_moves:
            return m
    except ValueError:
        pass
    if len(uci) == 4:
        for p in "qrbn":
            try:
                m = chess.Move.from_uci(uci + p)
                if m in board.legal_moves:
                    return m
            except ValueError:
                continue
    return None


class CastleApp:
    """Holds game state and Stockfish."""

    def __init__(self, repo_root: Path) -> None:
        self.repo_root = repo_root
        self.config = _load_config(repo_root)
        self.board = chess.Board()
        self._board_lock = threading.RLock()
        self._state_seq = 0
        self.selected_slug: str | None = None
        self.my_color = chess.WHITE
        self.mode: str = "engine"
        # Requested opponent strength. Stockfish's native UCI_Elo range on this machine is
        # [1320, 3190]. For requested values below 1320 we simulate weakness by sampling
        # suboptimal moves from multi-PV analysis.
        self.stockfish_elo: int = 1500
        self._engine: chess.engine.SimpleEngine | None = None
        self._lastmove: chess.Move | None = None
        self._resigned_by: chess.Color | None = None
        self.player_select: ui.select | None = None

    def ensure_engine(self) -> chess.engine.SimpleEngine | None:
        path = self.config.get("stockfish", {}).get("path", "")
        if not path or not Path(path).is_file():
            return None
        if self._engine is None:
            self._engine = chess.engine.SimpleEngine.popen_uci(path)
            sf = self.config.get("stockfish", {})
            self._engine.configure(
                {
                    "Threads": int(sf.get("threads", 4)),
                    "Hash": int(sf.get("hash_mb", 256)),
                }
            )
        self._apply_elo()
        return self._engine

    def _apply_elo(self) -> None:
        if self._engine is None:
            return
        # Configure Stockfish to the closest supported Elo. If the requested Elo is < 1320,
        # we run Stockfish at its minimum and simulate weakness by choosing suboptimal moves.
        eff = self.effective_stockfish_elo()
        self._engine.configure(
            {
                "UCI_LimitStrength": True,
                "UCI_Elo": int(eff),
            }
        )

    def effective_stockfish_elo(self) -> int:
        """Return the Elo value we actually configure into Stockfish."""
        e = int(self.stockfish_elo or 1500)
        return max(1320, min(3190, e))

    def is_simulated_low_elo(self) -> bool:
        return int(self.stockfish_elo or 0) < 1320

    @staticmethod
    def _score_to_cp(pov_score: chess.engine.PovScore, pov: chess.Color) -> int:
        """Convert score to centipawns from a POV (mate -> large magnitude)."""
        s = pov_score.pov(pov)
        if s.is_mate():
            m = s.mate()
            if m is None:
                return 0
            return 32000 - abs(m) if m > 0 else -(32000 - abs(m))
        sc = s.score()
        return int(sc) if sc is not None else 0

    def _choose_simulated_weak_move(self, eng: chess.engine.SimpleEngine) -> chess.Move | None:
        """Pick a plausible-but-weak move for requested Elo < 1320."""
        requested = int(self.stockfish_elo or 1320)
        # Temperature: lower Elo => higher randomness (more tolerance for worse moves).
        frac = max(0.0, min(1.0, (1320 - requested) / 1220.0))
        temp = 30.0 + frac * 370.0  # ~30 at 1320; ~400 at 100
        blunder_p = 0.02 + frac * 0.28  # 2%..30%

        k = 6
        limit = chess.engine.Limit(time=0.22, depth=12)
        try:
            infos = eng.analyse(self.board, limit, multipv=k)
        except Exception:
            return None

        if isinstance(infos, dict):
            infos = [infos]

        scored: list[tuple[chess.Move, int]] = []
        pov = self.board.turn
        for info in infos:
            pv = info.get("pv") or []
            if not pv:
                continue
            mv = pv[0]
            if mv not in self.board.legal_moves:
                continue
            sc = info.get("score")
            if sc is None:
                continue
            scored.append((mv, self._score_to_cp(sc, pov)))

        if not scored:
            # Fallback: any legal move
            try:
                return random.choice(list(self.board.legal_moves))
            except Exception:
                return None

        # Higher cp is better for side to move (POV).
        scored.sort(key=lambda t: t[1], reverse=True)
        best_cp = scored[0][1]
        deltas = [max(0, best_cp - cp) for _, cp in scored]

        if random.random() < blunder_p and len(scored) >= 3:
            # Choose among the worst 2 candidate lines.
            return random.choice([scored[-1][0], scored[-2][0]])

        # Softmax sampling over -delta/temp (larger delta => lower probability).
        weights = [math.exp(-(d / max(1e-6, temp))) for d in deltas]
        total = sum(weights)
        if total <= 0:
            return scored[0][0]
        r = random.random() * total
        acc = 0.0
        for (mv, _cp), w in zip(scored, weights):
            acc += w
            if acc >= r:
                return mv
        return scored[0][0]

    def shutdown_engine(self) -> None:
        if self._engine is not None:
            self._engine.quit()
            self._engine = None

    def current_player(self) -> PlayerInfo | None:
        if not self.selected_slug:
            return None
        return resolve_player(self.selected_slug, self.repo_root)

    def _ensure_lineup_unlocked(self) -> None:
        """Play Stockfish until it is the user's turn (caller must hold ``_board_lock``)."""
        for _ in range(256):
            if self.mode != "engine":
                break
            if self.board.is_game_over():
                break
            if self.board.turn == self.my_color:
                break
            self._engine_reply()

    def ensure_lineup(self) -> None:
        """In engine mode, play Stockfish moves until it is the user's turn or game ends."""
        with self._board_lock:
            self._ensure_lineup_unlocked()

    def reset_game(self) -> None:
        with self._board_lock:
            self.board.reset()
            self._lastmove = None
            self._resigned_by = None
            self._state_seq += 1
            self._ensure_lineup_unlocked()

    def resign(self, color: chess.Color | None = None) -> None:
        with self._board_lock:
            if self.board.is_game_over():
                return
            if self._resigned_by is not None:
                return
            self._resigned_by = self.board.turn if color is None else color
            self._state_seq += 1

    def _engine_reply(self) -> None:
        if self.mode != "engine":
            return
        if self.board.is_game_over():
            return
        if self._resigned_by is not None:
            return
        if self.board.turn == self.my_color:
            return
        eng = self.ensure_engine()
        if eng is None:
            return
        self._apply_elo()
        if self.is_simulated_low_elo():
            mv = self._choose_simulated_weak_move(eng)
            if mv is not None:
                self.board.push(mv)
                self._lastmove = mv
        else:
            limit = chess.engine.Limit(time=0.55, depth=16)
            result = eng.play(self.board, limit)
            if result.move is not None:
                self.board.push(result.move)
                self._lastmove = result.move

    def apply_move_from_client(self, uci: str) -> str | None:
        """Apply a move from the web UI; return error message or None."""
        with self._board_lock:
            if self._resigned_by is not None:
                return "Game already ended (resignation)"
            move = _parse_uci(self.board, uci.strip())
            if move is None:
                return "Illegal or ambiguous UCI"
            if move not in self.board.legal_moves:
                return "Illegal move"
            if self.mode == "engine" and self.board.turn != self.my_color:
                return "Not your turn"
            self.board.push(move)
            self._lastmove = move
            if self.mode == "engine" and not self.board.is_game_over():
                self._engine_reply()
            self._state_seq += 1
        return None

    def _status_text(self) -> str:
        if self._resigned_by is not None:
            return "Game over — resignation"
        res = _result_string(self.board)
        if res:
            return f"Game over — {res}"
        if self.mode == "engine" and self._engine is None:
            eng_path = self.config.get("stockfish", {}).get("path", "")
            if not eng_path or not Path(eng_path).is_file():
                return "Stockfish not found — set stockfish.path in config/settings.yaml"
        side = "White" if self.board.turn == chess.WHITE else "Black"
        return f"{side} to move"

    def _to_client_state_unlocked(self, error: str | None = None) -> dict[str, Any]:
        """Build client JSON (caller must hold ``_board_lock``)."""
        turn = "white" if self.board.turn == chess.WHITE else "black"
        myc = "white" if self.my_color == chess.WHITE else "black"
        game_over = self.board.is_game_over() or (self._resigned_by is not None)
        if self.mode == "human":
            your_turn = not game_over
        else:
            your_turn = (not game_over) and (self.board.turn == self.my_color)
        last_move_uci = self._lastmove.uci() if self._lastmove is not None else None
        if self._resigned_by is not None:
            res = "0-1" if self._resigned_by == chess.WHITE else "1-0"
        else:
            res = _result_string(self.board) or "*"
        return {
            "fen": self.board.fen(),
            "orientation": myc,
            "turn": turn,
            "myColor": myc,
            "mode": "engine" if self.mode == "engine" else "human",
            "stockfishElo": int(self.stockfish_elo),
            "effectiveStockfishElo": int(self.effective_stockfish_elo()),
            "simulatedLowElo": bool(self.is_simulated_low_elo()),
            "yourTurn": your_turn,
            "status": self._status_text(),
            "gameOver": game_over,
            "error": error,
            "seq": self._state_seq,
            "lastMoveUci": last_move_uci,
            "result": res,
        }

    def to_client_state(self, error: str | None = None) -> dict[str, Any]:
        with self._board_lock:
            return self._to_client_state_unlocked(error)


def _board_markup_html() -> str:
    """Embed the interactive board in an iframe (plain document; avoids NiceGUI/Vue DOM issues)."""
    return """
<div class="castle-board-shell q-pa-md">
  <iframe
    id="castle-board-iframe"
    title="Chess board"
    src="/castle/embed"
    class="castle-board-iframe"
    loading="eager"
  ></iframe>
</div>
<style>
  /* Give the board room; avoid horizontal scrolling in native window/webview. */
  .castle-board-shell { width: 100%; max-width: 100%; box-sizing: border-box; overflow-x: hidden; }
  .castle-board-iframe {
    width: 100%;
    max-width: 100%;
    /* Fixed-height iframe avoids clipping inside webviews; embedded page is responsive. */
    height: min(78vh, 620px);
    min-height: 520px;
    border: 0;
    border-radius: 12px;
    display: block;
    box-shadow: 0 4px 24px rgba(0,0,0,0.12);
    background: #fafafa;
  }
</style>
"""


def _castle_embed_document() -> str:
    """Standalone mini-page for the iframe.

    Uses **same-origin** assets only (under ``/castle-chess-assets/``): vendored jQuery, chessboard.js,
    CSS, and Wikipedia PNGs in ``static/castle-chess/``. External CDNs were unreliable (wrong npm paths,
    404 piece URLs, or blocked networks), which produced an empty board (squares but no pieces).
    """
    return dedent(
        """
        <!DOCTYPE html>
        <html lang="en">
        <head>
          <meta charset="utf-8"/>
          <meta name="viewport" content="width=device-width, initial-scale=1"/>
          <link rel="stylesheet" href="/castle-chess-assets/chessboard-1.0.0.min.css"/>
          <script src="/castle-chess-assets/jquery-3.7.1.min.js"></script>
          <script src="/castle-chess-assets/chessboard-1.0.0.min.js"></script>
          <style>
            :root { color-scheme: light dark; }
            body {
              margin: 0;
              padding: 12px;
              padding-bottom: 20px;
              font-family: ui-sans-serif, system-ui, -apple-system, Segoe UI, Roboto, sans-serif;
              background: linear-gradient(160deg, #f8f9fc 0%, #eef1f8 100%);
              min-height: 100vh;
              box-sizing: border-box;
              overflow-x: hidden;
            }
            #castle-game-status {
              min-height: 1.75rem;
              margin-bottom: 10px;
              font-weight: 600;
              font-size: 15px;
              color: #1a1d26;
            }
            #castle-chessboard { margin: 0 auto; max-width: 520px; width: 100%; box-sizing: border-box; }
            #castle-chessboard .castle-lastmove {
              box-shadow: inset 0 0 0 6px rgba(66, 133, 244, 0.35);
            }
            .castle-hint {
              font-size: 12px;
              color: #5c6370;
              margin-top: 12px;
              max-width: 440px;
              line-height: 1.45;
            }
          </style>
        </head>
        <body>
          <div id="castle-game-status"></div>
          <div id="castle-chessboard"></div>
          <p class="castle-hint">Drag to move. Promotion defaults to queen. The server is the source of truth for the position.</p>
          <script>
          (function () {
            var Cb = window.Chessboard || window.ChessBoard;
            var board = null;
            var pieceTheme = '/castle-chess-assets/wikipedia/{piece}.png';
            var lastSeq = -1;
            var lastOrientation = null;
            var moveInFlight = false;
            function computeBoardWidthPx() {
              // Use viewport width (minus padding) so we never render wider than visible area.
              var vw = Math.max(
                320,
                (document.documentElement && document.documentElement.clientWidth ? document.documentElement.clientWidth : window.innerWidth || 0)
              );
              var padding = 24; // body padding left+right
              var w = Math.max(320, vw - padding);
              return Math.max(320, Math.min(520, Math.floor(w)));
            }
            function highlightLastMove(uci) {
              if (!uci || typeof uci !== 'string' || uci.length < 4) { return; }
              var src = uci.slice(0, 2);
              var dst = uci.slice(2, 4);
              try {
                window.jQuery('#castle-chessboard .square-55d63').removeClass('castle-lastmove');
                window.jQuery('#castle-chessboard .square-' + src).addClass('castle-lastmove');
                window.jQuery('#castle-chessboard .square-' + dst).addClass('castle-lastmove');
              } catch (e) {
                // ignore
              }
            }
            function applyServerState(data) {
              if (data == null || typeof data !== 'object') { return; }
              if (data.seq !== undefined && data.seq !== null) {
                if (data.seq < lastSeq) { return; }
                lastSeq = data.seq;
              }
              var st = document.getElementById('castle-game-status');
              var lm = data.lastMoveUci ? ('  •  last: ' + data.lastMoveUci) : '';
              if (st) { st.textContent = (data.status || '') + lm; }
              window.__mode = data.mode;
              window.__turn = data.turn;
              window.__myColor = data.myColor;
              window.__yourTurn = data.yourTurn;
              window.__gameOver = data.gameOver;
              if (!board) { return; }
              var o = data.orientation;
              if (lastOrientation !== o) {
                board.orientation(o);
                lastOrientation = o;
              }
              requestAnimationFrame(function () {
                board.position(data.fen, true);
                highlightLastMove(data.lastMoveUci);
              });
            }
            window.__castleApply = applyServerState;
            window.castleReload = function () {
              return fetch('/api/castle/state')
                .then(function (r) { return r.json(); })
                .then(function (data) { applyServerState(data); });
            };
            function onDragStart(source, piece) {
              if (moveInFlight) { return false; }
              if (window.__gameOver) { return false; }
              var turn = window.__turn;
              var pc = /^w/.test(piece) ? 'white' : 'black';
              if (pc !== turn) { return false; }
              if (window.__mode === 'engine' && pc !== window.__myColor) { return false; }
              return true;
            }
            function onDrop(source, target, piece) {
              if (!target || source === target) { return; }
              if (moveInFlight) { return 'snapback'; }
              var uci = source + target;
              if (piece && (piece === 'wP' || piece === 'bP')) {
                var tr = target[1];
                if ((piece === 'wP' && tr === '8') || (piece === 'bP' && tr === '1')) {
                  uci = uci + 'q';
                }
              }
              moveInFlight = true;
              var xhr = new XMLHttpRequest();
              xhr.open('POST', '/api/castle/move', false);
              xhr.setRequestHeader('Content-Type', 'application/json');
              try {
                xhr.send(JSON.stringify({ uci: uci }));
              } catch (e) {
                moveInFlight = false;
                return 'snapback';
              }
              var data;
              try {
                data = JSON.parse(xhr.responseText);
              } catch (e) {
                moveInFlight = false;
                return 'snapback';
              }
              moveInFlight = false;
              if (data.error) { return 'snapback'; }
              applyServerState(data);
            }
            function fail(msg) {
              var st = document.getElementById('castle-game-status');
              if (st) { st.textContent = msg; }
              console.error('CASTLE:', msg);
            }
            if (typeof window.jQuery === 'undefined') {
              fail('jQuery failed to load from /castle-chess-assets/');
              return;
            }
            if (typeof Cb !== 'function') {
              fail('chessboard.js failed to load (Chessboard is not a function).');
              return;
            }
            fetch('/api/castle/state')
              .then(function (r) {
                if (!r.ok) { throw new Error('HTTP ' + r.status); }
                return r.json();
              })
              .then(function (data) {
                window.__mode = data.mode;
                lastOrientation = data.orientation;
                var el = document.getElementById('castle-chessboard');
                if (el) { el.style.width = computeBoardWidthPx() + 'px'; }
                board = Cb('castle-chessboard', {
                  position: data.fen,
                  draggable: true,
                  orientation: data.orientation,
                  pieceTheme: pieceTheme,
                  onDragStart: onDragStart,
                  onDrop: onDrop
                });
                window.__castleBoard = board;
                if (data.seq !== undefined) { lastSeq = data.seq; }
                applyServerState(data);
              })
              .catch(function (e) {
                fail('Could not reach /api/castle/state: ' + (e && e.message ? e.message : e));
              });

            window.addEventListener('resize', function () {
              if (!board) { return; }
              var el = document.getElementById('castle-chessboard');
              if (el) { el.style.width = computeBoardWidthPx() + 'px'; }
              if (typeof board.resize === 'function') { board.resize(); }
            });
          })();
          </script>
        </body>
        </html>
        """
    ).strip()


def _iframe_reload_js() -> str:
    """Reload board state inside the iframe from the NiceGUI parent page."""
    return dedent(
        """
        return (async function() {
          for (var i = 0; i < 80; i++) {
            var f = document.getElementById('castle-board-iframe');
            if (f && f.contentWindow && typeof f.contentWindow.castleReload === 'function') {
              return await f.contentWindow.castleReload();
            }
            await new Promise(function(r) { setTimeout(r, 50); });
          }
        })();
        """
    ).strip()


def main() -> None:
    repo_root = repo_root_from_here(Path(__file__))
    state = CastleApp(repo_root)

    # Vendored chessboard.js + jQuery + Wikipedia PNGs (see static/castle-chess/). Same-origin only.
    assets_dir = repo_root / "static" / "castle-chess"
    if assets_dir.is_dir():
        app.add_static_files("/castle-chess-assets", assets_dir)

    @app.on_shutdown
    def _on_shutdown() -> None:
        state.shutdown_engine()

    @app.get("/api/castle/state")
    async def api_get_state() -> JSONResponse:
        with state._board_lock:
            state._ensure_lineup_unlocked()
            payload = state._to_client_state_unlocked(None)
        return JSONResponse(payload)

    @app.post("/api/castle/move")
    async def api_post_move(request: Request) -> JSONResponse:
        body = await request.json()
        uci = str(body.get("uci", ""))
        err = state.apply_move_from_client(uci)
        with state._board_lock:
            payload = state._to_client_state_unlocked(err)
        return JSONResponse(payload)

    @app.get("/castle/embed", response_class=HTMLResponse)
    async def castle_board_embed() -> HTMLResponse:
        """Self-contained board page for ``<iframe src='/castle/embed'>`` (reliable vs NiceGUI DOM)."""
        return HTMLResponse(content=_castle_embed_document())

    players_list: list[PlayerInfo] = []

    def refresh_players() -> None:
        nonlocal players_list
        players_list = list_players(repo_root)
        opts = {
            p.slug: f"{p.display_name}  ({count_pgns(p.games_dir)} pgns)"
            for p in players_list
        }
        if state.player_select:
            state.player_select.options = opts
            if opts:
                if state.selected_slug not in opts:
                    state.selected_slug = next(iter(opts.keys()))
                state.player_select.value = state.selected_slug
            state.player_select.update()

    with ui.header().classes("items-center q-px-md q-py-sm bg-primary text-white"):
        with ui.row().classes("w-full items-center justify-between"):
            with ui.column().classes("gap-none"):
                ui.label("CASTLE").classes("text-h6 text-weight-bold text-white")
                ui.label("Concept-Adaptive Skill-Tuned Language Explanations").classes(
                    "text-caption text-white text-weight-regular"
                )
            top_right = ui.label("").classes("text-caption text-white text-weight-medium")

    # Two-column layout: setup on left, board on right.
    with ui.row().classes("w-full no-wrap items-start q-pa-md gap-md"):
        with ui.card().classes("w-96 min-w-[320px] gap-3 p-4"):
            ui.label("Session").classes("text-subtitle2 text-weight-medium")
            ui.label("Player profile").classes("text-caption text-grey-7")
            state.player_select = ui.select(
                {},
                value=None,
                label="Active player (saved games + future LLM context)",
                on_change=lambda e: setattr(state, "selected_slug", e.value),
            ).classes("w-full")

            ui.label("You play as").classes("text-caption text-grey-7 mt-2")

            async def on_color_change(e: Any) -> None:
                state.my_color = (
                    chess.WHITE if e.value == "White" else chess.BLACK
                )
                state.ensure_lineup()
                await ui.run_javascript(_iframe_reload_js(), timeout=30.0)

            ui.radio(
                ["White", "Black"],
                value="White",
                on_change=on_color_change,
            )

            ui.label("Mode").classes("text-caption text-grey-7 mt-2")

            async def on_mode_change(e: Any) -> None:
                state.mode = (
                    "engine" if e.value == "vs Stockfish" else "human"
                )
                state.ensure_lineup()
                await ui.run_javascript(_iframe_reload_js(), timeout=30.0)

            ui.radio(
                ["vs Stockfish", "Two-player (same device)"],
                value="vs Stockfish",
                on_change=on_mode_change,
            )

            async def on_elo_change(e: Any) -> None:
                # Apply immediately and refresh the board so it can't feel "stuck".
                state.stockfish_elo = int(e.value or 1500)
                state._apply_elo()
                state.ensure_lineup()
                await ui.run_javascript(_iframe_reload_js(), timeout=30.0)

            ui.number(
                label="Stockfish Elo (approx.)",
                value=1500,
                min=100,
                max=2800,
                on_change=on_elo_change,
            )

            ui.button(
                "New player…",
                on_click=lambda: new_player_dialog.open(),
            ).classes("w-full")

            ui.separator()

            async def reset_game_ui() -> None:
                state.reset_game()
                await ui.run_javascript(_iframe_reload_js(), timeout=30.0)
                ui.notify("New game started", type="positive")

            ui.button("New game", on_click=reset_game_ui).classes("w-full")

            async def resign_ui() -> None:
                state.resign()
                await ui.run_javascript(_iframe_reload_js(), timeout=30.0)
                ui.notify("Resigned", type="warning")

            ui.button("Resign", on_click=resign_ui).props("color=negative outline").classes(
                "w-full"
            )

            def save_pgn() -> None:
                pl = state.current_player()
                if not pl:
                    ui.notify("Select a player first", type="warning")
                    return
                with state._board_lock:
                    if not state.board.move_stack:
                        ui.notify("No moves to save", type="warning")
                        return
                    if state._resigned_by is not None:
                        res = "0-1" if state._resigned_by == chess.WHITE else "1-0"
                    else:
                        res = _result_string(state.board) or "*"
                    wn = pl.display_name if state.my_color == chess.WHITE else "Opponent"
                    bn = "Opponent" if state.my_color == chess.WHITE else pl.display_name
                    if state.mode == "engine":
                        tag = f"Stockfish ~{state.stockfish_elo}"
                        if state.my_color == chess.WHITE:
                            bn = tag
                        else:
                            wn = tag
                    pgn_text = _build_pgn(state.board, wn, bn, res)
                path = save_game_pgn(pl, pgn_text, repo_root)
                ui.notify(f"Saved {path.name}", type="positive")
                refresh_players()

            ui.button("Save PGN to player folder", on_click=save_pgn).classes("w-full")

            llm_info = ui.label("").classes("text-caption")

            def update_llm_hint() -> None:
                pl = state.current_player()
                if pl:
                    llm_info.text = (
                        f"Data folder: {pl.games_dir} — "
                        f"LLM coaching will use this profile when wired in."
                    )
                else:
                    llm_info.text = "Select a player for future LLM-conditioned coaching."

            ui.timer(1.0, update_llm_hint)

            def update_top_right() -> None:
                if state.mode == "engine":
                    req = int(state.stockfish_elo or 1500)
                    eff = state.effective_stockfish_elo()
                    if state.is_simulated_low_elo():
                        top_right.text = f"Opponent: Stockfish • Elo {req} (sim; base {eff})"
                    else:
                        top_right.text = f"Opponent: Stockfish • Elo {eff}"
                else:
                    top_right.text = "Opponent: Human (same device)"

            ui.timer(0.5, update_top_right)

        with ui.column().classes("flex-grow gap-3 min-w-0"):
            ui.label("Board").classes("text-subtitle2 text-weight-medium")
            ui.html(_board_markup_html(), sanitize=False).classes("w-full")

    new_player_dialog = ui.dialog()

    with new_player_dialog, ui.card():
        ui.label("Create player profile")
        name_input = ui.input("Display name (e.g. Chris Z)").classes("w-full")

        def confirm_new() -> None:
            raw = (name_input.value or "").strip()
            if not raw:
                ui.notify("Enter a name", type="warning")
                return
            create_player(raw, repo_root)
            new_player_dialog.close()
            refresh_players()
            ui.notify(f"Created profile for {raw}", type="positive")

        with ui.row():
            ui.button("Create", on_click=confirm_new)
            ui.button("Cancel", on_click=new_player_dialog.close)

    refresh_players()
    state.reset_game()

    ui.run(
        title="CASTLE",
        port=8765,
        reload=False,
        # Native desktop window (web tech under the hood).
        native=True,
        window_size=(2400, 1500),
        show=False,
    )


if __name__ in {"__main__", "__mp_main__"}:
    main()
