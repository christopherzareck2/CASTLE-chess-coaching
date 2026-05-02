"""Rule-based concept classifier.

This module assigns a single primary concept label to engine-flagged mistakes.
It is intentionally heuristic and rule-based (no learned model).
"""

from __future__ import annotations

import chess

class ConceptClassifier:
    """Assign a primary concept category to an engine-flagged error."""

    CATEGORIES = [
        "king_safety",
        "tactical",
        "piece_activity",
        "pawn_structure",
        "development",
    ]

    def classify_error(self, move_dict: dict) -> str:
        """Classify one analyzed move dict into a single concept label.

        Args:
            move_dict: One element from :meth:`analysis.engine.EngineAnalyzer.analyze_game`.
                Expected keys include ``move_number``, ``move`` (UCI), ``best_move`` (UCI),
                ``cp_loss``, ``is_error``, ``is_blunder``, and ``board_fen``.

        Returns:
            One of :attr:`CATEGORIES` or ``"unknown"``.
        """
        try:
            board = chess.Board(str(move_dict["board_fen"]))
        except Exception:
            return "unknown"

        played = self._parse_uci(board, move_dict.get("move"))
        if played is None:
            return "unknown"
        best = self._parse_uci(board, move_dict.get("best_move"))

        # Apply rules in order (first match wins).
        if self._is_tactical(board, played, best):
            return "tactical"
        if self._is_king_safety(board, played, best):
            return "king_safety"
        if self._is_pawn_structure(board, played, best):
            return "pawn_structure"
        if self._is_piece_activity(board, played, best, int(move_dict.get("move_number", 0) or 0)):
            return "piece_activity"
        if self._is_development(board, played, best, int(move_dict.get("move_number", 0) or 0)):
            return "development"
        return "unknown"

    def classify_game(self, game_analysis: list[dict]) -> list[dict]:
        """Annotate a full game analysis with concept labels.

        Args:
            game_analysis: Output of :meth:`analysis.engine.EngineAnalyzer.analyze_game`.

        Returns:
            A new list of dicts. Each dict is copied from the input with an added
            ``concept`` field:
            - for error moves (``is_error`` true): a concept label string
            - otherwise: ``None``
        """
        out: list[dict] = []
        for row in game_analysis:
            r = dict(row)
            if bool(r.get("is_error")):
                r["concept"] = self.classify_error(r)
            else:
                r["concept"] = None
            out.append(r)
        return out

    # -------------------------
    # Parsing / utilities
    # -------------------------

    def _parse_uci(self, board: chess.Board, uci: object) -> chess.Move | None:
        if not isinstance(uci, str) or not uci:
            return None
        try:
            m = chess.Move.from_uci(uci)
        except ValueError:
            return None
        return m if m in board.legal_moves else None

    @staticmethod
    def _captured_square(board: chess.Board, move: chess.Move) -> chess.Square:
        """Return the square of the captured piece (handles en passant)."""
        if board.is_en_passant(move):
            # Captured pawn is behind the target square.
            file_ = chess.square_file(move.to_square)
            rank_ = chess.square_rank(move.from_square)
            return chess.square(file_, rank_)
        return move.to_square

    @staticmethod
    def _moved_piece(board: chess.Board, move: chess.Move) -> chess.Piece | None:
        return board.piece_at(move.from_square)

    @staticmethod
    def _count_attacked_enemy_pieces_by_moved_piece(
        board_after: chess.Board,
        moved_to: chess.Square,
        mover_color: chess.Color,
    ) -> int:
        attacked = board_after.attacks(moved_to)
        enemy = not mover_color
        c = 0
        for sq in attacked:
            p = board_after.piece_at(sq)
            if p is not None and p.color == enemy:
                c += 1
        return c

    @staticmethod
    def _has_hanging_piece(board: chess.Board, victim_color: chess.Color) -> bool:
        """Any piece attacked and undefended (excluding king)."""
        attacker_color = not victim_color
        for piece_type in (
            chess.QUEEN,
            chess.ROOK,
            chess.BISHOP,
            chess.KNIGHT,
            chess.PAWN,
        ):
            for sq in board.pieces(piece_type, victim_color):
                if board.attackers(attacker_color, sq) and not board.attackers(victim_color, sq):
                    return True
        return False

    @staticmethod
    def _count_isolated_pawns(board: chess.Board, color: chess.Color) -> int:
        pawns = list(board.pieces(chess.PAWN, color))
        pawn_files = {chess.square_file(sq) for sq in pawns}
        isolated = 0
        for sq in pawns:
            f = chess.square_file(sq)
            if (f - 1 not in pawn_files) and (f + 1 not in pawn_files):
                isolated += 1
        return isolated

    @staticmethod
    def _has_doubled_pawns(board: chess.Board, color: chess.Color) -> bool:
        pawns = list(board.pieces(chess.PAWN, color))
        counts = [0] * 8
        for sq in pawns:
            counts[chess.square_file(sq)] += 1
        return any(c >= 2 for c in counts)

    @staticmethod
    def _passed_pawn_squares(board: chess.Board, color: chess.Color) -> set[chess.Square]:
        """Return set of passed pawn squares for `color` (simple definition)."""
        pawns = list(board.pieces(chess.PAWN, color))
        enemy = not color
        enemy_pawns = list(board.pieces(chess.PAWN, enemy))
        enemy_by_file: dict[int, list[int]] = {f: [] for f in range(8)}
        for sq in enemy_pawns:
            enemy_by_file[chess.square_file(sq)].append(chess.square_rank(sq))

        out: set[chess.Square] = set()
        for sq in pawns:
            f = chess.square_file(sq)
            r = chess.square_rank(sq)
            files = [ff for ff in (f - 1, f, f + 1) if 0 <= ff <= 7]
            blocked = False
            for ff in files:
                for er in enemy_by_file.get(ff, []):
                    if color == chess.WHITE:
                        if er > r:
                            blocked = True
                            break
                    else:
                        if er < r:
                            blocked = True
                            break
                if blocked:
                    break
            if not blocked:
                out.add(sq)
        return out

    @staticmethod
    def _minor_pieces_undeveloped_count(board: chess.Board, color: chess.Color) -> int:
        if color == chess.WHITE:
            starts = [chess.B1, chess.G1, chess.C1, chess.F1]
        else:
            starts = [chess.B8, chess.G8, chess.C8, chess.F8]
        c = 0
        for sq in starts:
            p = board.piece_at(sq)
            if p is not None and p.color == color and p.piece_type in (chess.KNIGHT, chess.BISHOP):
                c += 1
        return c

    # -------------------------
    # Concept checks (ordered)
    # -------------------------

    def _is_tactical(self, board: chess.Board, played: chess.Move, best: chess.Move | None) -> bool:
        us = board.turn
        opp = not us

        if best is not None:
            # Best is capture, played isn't.
            if board.is_capture(best) and not board.is_capture(played):
                return True
            # Best gives check, played doesn't.
            if board.gives_check(best) and not board.gives_check(played):
                return True
            # Best forks 2+ enemy pieces with moved piece.
            try:
                b2 = board.copy()
                b2.push(best)
                attacked = self._count_attacked_enemy_pieces_by_moved_piece(b2, best.to_square, us)
                if attacked >= 2:
                    return True
            except Exception:
                pass
            # Opponent has a hanging piece which best captures and played does not.
            if board.is_capture(best):
                cap_sq = self._captured_square(board, best)
                victim = board.piece_at(cap_sq)
                if victim is not None and victim.color == opp:
                    hanging = bool(board.attackers(us, cap_sq)) and not bool(board.attackers(opp, cap_sq))
                    if hanging:
                        played_captures_same = board.is_capture(played) and (
                            self._captured_square(board, played) == cap_sq
                        )
                        if not played_captures_same:
                            return True

        # After played, opponent can capture one of our undefended pieces.
        try:
            after = board.copy()
            after.push(played)
            # after.turn == opp
            for pt in (chess.QUEEN, chess.ROOK, chess.BISHOP, chess.KNIGHT, chess.PAWN):
                for sq in after.pieces(pt, us):
                    if after.attackers(opp, sq) and not after.attackers(us, sq):
                        return True
        except Exception:
            pass

        return False

    def _is_king_safety(self, board: chess.Board, played: chess.Move, best: chess.Move | None) -> bool:
        us = board.turn
        king_sq = board.king(us)
        if king_sq is None:
            return False

        # Broken pawn shield without castling rights on back rank.
        if (not board.has_castling_rights(us)) and chess.square_rank(king_sq) in (0, 7):
            kf = chess.square_file(king_sq)
            files = [f for f in (kf - 1, kf, kf + 1) if 0 <= f <= 7]
            shield_rank = 1 if us == chess.WHITE else 6
            pawns = 0
            for f in files:
                sq = chess.square(f, shield_rank)
                p = board.piece_at(sq)
                if p is not None and p.color == us and p.piece_type == chess.PAWN:
                    pawns += 1
            if pawns < 2:
                return True

        # Best move is castling or king move; played isn't.
        if best is not None:
            best_piece = self._moved_piece(board, best)
            played_piece = self._moved_piece(board, played)
            if best_piece is not None and best_piece.color == us:
                if board.is_castling(best) or best_piece.piece_type == chess.KING:
                    if not board.is_castling(played) and not (
                        played_piece is not None and played_piece.piece_type == chess.KING
                    ):
                        return True

        # Played moved a pawn shielding king (files around king, pawn from shield rank).
        played_piece = self._moved_piece(board, played)
        if played_piece is not None and played_piece.color == us and played_piece.piece_type == chess.PAWN:
            kf = chess.square_file(king_sq)
            ff = chess.square_file(played.from_square)
            shield_rank = 1 if us == chess.WHITE else 6
            if abs(ff - kf) <= 1 and chess.square_rank(played.from_square) == shield_rank:
                return True

        # After played, opponent has a checking move available that wasn't before.
        try:
            before_opp = chess.Board(board.fen())
            before_opp.turn = not board.turn
            before_has_check = any(before_opp.gives_check(m) for m in before_opp.legal_moves)

            after = board.copy()
            after.push(played)
            after_has_check = any(after.gives_check(m) for m in after.legal_moves)
            if after_has_check and not before_has_check:
                return True
        except Exception:
            pass

        return False

    def _is_pawn_structure(self, board: chess.Board, played: chess.Move, best: chess.Move | None) -> bool:
        us = board.turn
        opp = not us

        after = board.copy()
        after.push(played)

        # Creates doubled pawns.
        if self._has_doubled_pawns(after, us):
            before_doubled = self._has_doubled_pawns(board, us)
            if not before_doubled:
                return True

        # Creates isolated pawn (increase in isolated pawns).
        if self._count_isolated_pawns(after, us) > self._count_isolated_pawns(board, us):
            return True

        # Best captures toward center; played captures away.
        if best is not None and board.is_capture(best) and board.is_capture(played):
            bp = self._moved_piece(board, best)
            pp = self._moved_piece(board, played)
            if bp is not None and pp is not None and bp.piece_type == chess.PAWN and pp.piece_type == chess.PAWN:
                def center_dist(file_: int) -> float:
                    return abs(file_ - 3.5)

                bf0 = chess.square_file(best.from_square)
                bf1 = chess.square_file(best.to_square)
                pf0 = chess.square_file(played.from_square)
                pf1 = chess.square_file(played.to_square)
                best_toward = center_dist(bf1) < center_dist(bf0)
                played_toward = center_dist(pf1) < center_dist(pf0)
                if best_toward and not played_toward:
                    return True

        # Played trades a pawn giving opponent a passed pawn (increase).
        played_piece = self._moved_piece(board, played)
        if played_piece is not None and played_piece.piece_type == chess.PAWN and board.is_capture(played):
            before_passed = len(self._passed_pawn_squares(board, opp))
            after_passed = len(self._passed_pawn_squares(after, opp))
            if after_passed > before_passed:
                return True

        return False

    def _is_piece_activity(
        self,
        board: chess.Board,
        played: chess.Move,
        best: chess.Move | None,
        move_number: int,
    ) -> bool:
        us = board.turn

        moved_piece = self._moved_piece(board, played)
        if moved_piece is None or moved_piece.color != us:
            return False

        # Moved piece has fewer legal moves after than before (mobility drop).
        try:
            before_moves = [m for m in board.legal_moves if m.from_square == played.from_square]
            after = board.copy()
            after.push(played)
            after_for_us = chess.Board(after.fen())
            after_for_us.turn = us
            after_moves = [m for m in after_for_us.legal_moves if m.from_square == played.to_square]
            if len(after_moves) + 1 < len(before_moves):
                return True
        except Exception:
            pass

        # Best develops a minor piece to an active square; played doesn't.
        if best is not None:
            best_piece = self._moved_piece(board, best)
            if best_piece is not None and best_piece.color == us and best_piece.piece_type in (chess.KNIGHT, chess.BISHOP):
                if self._is_from_starting_square(best_piece, us, best.from_square):
                    try:
                        b2 = board.copy()
                        b2.push(best)
                        attacks = len(list(b2.attacks(best.to_square)))
                    except Exception:
                        attacks = 0
                    played_develops = (
                        moved_piece.piece_type in (chess.KNIGHT, chess.BISHOP)
                        and self._is_from_starting_square(moved_piece, us, played.from_square)
                    )
                    if attacks >= 8 and not played_develops:
                        return True

        # Back-rank piece placement when could be centralized (simple heuristic: retreat to back rank).
        if chess.square_rank(played.to_square) in (0, 7) and moved_piece.piece_type in (
            chess.QUEEN,
            chess.BISHOP,
            chess.KNIGHT,
        ):
            if move_number <= 20:
                return True

        return False

    def _is_development(
        self,
        board: chess.Board,
        played: chess.Move,
        best: chess.Move | None,
        move_number: int,
    ) -> bool:
        us = board.turn
        moved_piece = self._moved_piece(board, played)
        if moved_piece is None or moved_piece.color != us:
            return False

        undeveloped = self._minor_pieces_undeveloped_count(board, us)

        # Opening move 1-12 and too many minors undeveloped.
        if 1 <= move_number <= 12 and undeveloped > 3:
            return True

        # Queen move before move 8 while minors undeveloped.
        if move_number <= 8 and moved_piece.piece_type == chess.QUEEN and undeveloped >= 1:
            return True

        # Rook pawn move early while pieces are undeveloped.
        if move_number <= 10 and moved_piece.piece_type == chess.PAWN:
            f = chess.square_file(played.from_square)
            if f in (0, 7) and undeveloped >= 1:
                return True

        # Best develops a new piece and played does not.
        if best is not None:
            best_piece = self._moved_piece(board, best)
            if best_piece is not None and best_piece.color == us and best_piece.piece_type in (chess.KNIGHT, chess.BISHOP):
                best_develops = self._is_from_starting_square(best_piece, us, best.from_square)
                played_develops = (
                    moved_piece.piece_type in (chess.KNIGHT, chess.BISHOP)
                    and self._is_from_starting_square(moved_piece, us, played.from_square)
                )
                if best_develops and not played_develops:
                    return True

        return False

    @staticmethod
    def _is_from_starting_square(piece: chess.Piece, color: chess.Color, square: chess.Square) -> bool:
        if piece.piece_type == chess.KNIGHT:
            return square in ([chess.B1, chess.G1] if color == chess.WHITE else [chess.B8, chess.G8])
        if piece.piece_type == chess.BISHOP:
            return square in ([chess.C1, chess.F1] if color == chess.WHITE else [chess.C8, chess.F8])
        return False
