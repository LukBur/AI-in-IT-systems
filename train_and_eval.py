"""
train_and_eval.py
Ulepszony silnik CFOP (6-kolorowy Cross, dynamiczne sloty F2L, redukcja ruchów)
oraz trening selektora wariantów ML (Listwise Ranking + augmentacja y-symetrii).
"""

from __future__ import annotations
import csv
import os
import random
import time
from typing import Callable, Dict, List, Optional, Tuple
import numpy as np

from cube_env import (
    AlgorithmDatabase,
    CFOPController,
    MOVE_PERMS,
    RubiksCube,
    _strip_auf,
    count_moves,
    parse_alg,
)


# ==============================================================================
# 1. REDUKCJA ZBĘDNYCH RUCHÓW NA STYKU ETAPÓW
# ==============================================================================


def simplify_tokens(tokens: List[str]) -> List[str]:
    """Scala sąsiednie ruchy tej samej ściany/rotacji (np. U + U' -> brak, R + R -> R2)."""

    def parse_tok(t: str) -> Tuple[str, int]:
        if len(t) >= 2 and t[1] == "w":
            base, mod = t[0].lower(), t[2:]
        elif len(t) >= 2 and t[0] == "2" and t[1] in "RUDFBL":
            base, mod = t[1].lower(), t[2:]
        else:
            base, mod = t[0], t[1:]

        if mod in ("", "3'"):
            amt = 1
        elif mod in ("2", "2'"):
            amt = 2
        elif mod in ("'", "3"):
            amt = 3
        else:
            amt = 1
        return base, amt

    def format_tok(base: str, amt: int) -> Optional[str]:
        amt %= 4
        if amt == 0:
            return None
        if amt == 1:
            return base
        if amt == 2:
            return f"{base}2"
        return f"{base}'"

    stack: List[Tuple[str, int]] = []
    for tok in tokens:
        b, a = parse_tok(tok)
        if stack and stack[-1][0] == b:
            prev_b, prev_a = stack.pop()
            merged = (prev_a + a) % 4
            if merged != 0:
                stack.append((b, merged))
        else:
            stack.append((b, a))

    return [format_tok(b, a) for b, a in stack if format_tok(b, a) is not None]


# ==============================================================================
# 2. ROZSZERZONY KONTROLER CFOP (COLOR-NEUTRAL CROSS + DYNAMICZNE SLOTY F2L)
# ==============================================================================


class SmartCFOPController:
    """
    Rozszerza CFOPController o:
      1. 6-kolorowy Cross (wybór najkrótszego krzyża spośród wszystkich 6 ścian).
      2. Dynamiczny wybór slotu F2L (ocena wszystkich nieułożonych slotów jednocześnie).
      3. Scalanie ruchów na granicy etapów (simplify_tokens).
    """

    def __init__(self, db: AlgorithmDatabase):
        self.base = CFOPController(db)

    def solve(
        self,
        cube: RubiksCube,
        selector_fn: Optional[
            Callable[[str, RubiksCube, List[Tuple[str, str]]], int]
        ] = None,
    ) -> Dict:
        work = cube.copy()
        stages: Dict[str, str] = {}

        # 1. Color-Neutral Cross (sprawdzenie wszystkich 6 orientacji)
        best_rot = ""
        best_cross_alg = ""
        best_cross_score = (999, 999)
        for rot in ("", "x2", "z", "z'", "x", "x'"):
            c_try = work.copy().apply_alg(rot)
            c_alg = self.base.solve_cross(c_try)
            c_tokens = (
                parse_alg(" ".join(c_alg))
                if isinstance(c_alg, (list, tuple))
                else parse_alg(c_alg)
            )
            merged_tokens = simplify_tokens(parse_alg(rot) + c_tokens)
            stm, etm = count_moves(" ".join(merged_tokens))
            if (stm, etm) < best_cross_score:
                best_cross_score = (stm, etm)
                best_cross_alg = " ".join(merged_tokens)

        work.apply_alg(best_cross_alg)
        stages["Cross"] = best_cross_alg

        # 2. Dynamiczne F2L (wybór najlepszej pary: slot + wariant)
        slot_rot_to_fr = {"FR": "", "BR": "y", "BL": "y2", "FL": "y'"}
        for step_idx in range(1, 5):
            unsolved = [
                sl for sl in ("FR", "BR", "BL", "FL") if not work.is_slot_solved(sl)
            ]
            if not unsolved:
                break

            all_cands: List[Tuple[str, str]] = []
            for sl in unsolved:
                rot = slot_rot_to_fr[sl]
                probe = work.copy().apply_alg(rot)
                sl_cands = self.base.get_f2l_candidates(probe)
                for name, alg in sl_cands:
                    full_cand = " ".join(simplify_tokens(parse_alg(f"{rot} {alg}")))
                    all_cands.append((f"{sl}:{name}", full_cand))

            if not all_cands:
                break

            if len(all_cands) == 1 or selector_fn is None:
                chosen_idx = 0
            else:
                chosen_idx = selector_fn(f"F2L_{step_idx}", work, all_cands)

            chosen_name, chosen_alg = all_cands[chosen_idx]
            work.apply_alg(chosen_alg)
            stages[f"F2L_{step_idx} ({chosen_name})"] = chosen_alg

        # Awaryjne domknięcie F2L, gdyby jakikolwiek slot pozostał nieułożony
        if not work.is_f2l_solved():
            rem_res = self.base.solve(work, selector_fn=selector_fn)
            full_tokens = simplify_tokens(
                parse_alg(" ".join(stages.values()) + " " + rem_res["solution"])
            )
            full_sol = " ".join(full_tokens)
            stm, etm = count_moves(full_sol)
            work = cube.copy().apply_alg(full_sol)
            return {
                "solved": work.is_solved(),
                "solution": full_sol,
                "stm": stm,
                "etm": etm,
                "stages": stages,
            }

        # 3. OLL
        if not work.is_oll_solved():
            oll_cands = self.base.get_oll_candidates(work)
            idx = (
                0
                if (len(oll_cands) <= 1 or selector_fn is None)
                else selector_fn("OLL", work, oll_cands)
            )
            _, oll_alg = oll_cands[idx]
            work.apply_alg(oll_alg)
            stages["OLL"] = oll_alg

        # 4. PLL
        if not work.is_solved():
            pll_cands = self.base.get_pll_candidates(work)
            idx = (
                0
                if (len(pll_cands) <= 1 or selector_fn is None)
                else selector_fn("PLL", work, pll_cands)
            )
            _, pll_alg = pll_cands[idx]
            work.apply_alg(pll_alg)
            stages["PLL"] = pll_alg

        full_tokens = simplify_tokens(parse_alg(" ".join(stages.values())))
        full_sol = " ".join(full_tokens)
        stm, etm = count_moves(full_sol)
        return {
            "solved": work.is_solved(),
            "solution": full_sol,
            "stm": stm,
            "etm": etm,
            "stages": stages,
        }


# ==============================================================================
# 3. WCZYTYWANIE CSV I REJESTRACJA WARIANTÓW (BEZ WYCIEKU DANYCH)
# ==============================================================================


def load_clean_solves(csv_path: str) -> List[Dict]:
    """Wczytuje ułożenia z reco_rubik_dataset_cleaned.csv bez modyfikowania bazy wariantów."""
    if not os.path.exists(csv_path) or os.path.getsize(csv_path) == 0:
        return []

    with open(csv_path, mode="r", encoding="utf-8-sig", newline="") as f:
        header_line = f.readline()
        f.seek(0)
        delimiter = max((",", ";", "\t"), key=lambda d: header_line.count(d))
        if header_line.count(delimiter) == 0:
            delimiter = ","

        reader = csv.DictReader(f, delimiter=delimiter)
        norm = {h.strip().lower(): h for h in (reader.fieldnames or []) if h}
        scr_col = next(
            (norm[k] for k in ("scramble", "scr", "setup") if k in norm), None
        )
        rec_col = next(
            (
                norm[k]
                for k in (
                    "raw_reconstruction",
                    "reconstruction",
                    "reco",
                    "solution",
                    "moves",
                )
                if k in norm
            ),
            None,
        )
        time_col = next(
            (norm[k] for k in ("time_sec", "time", "result", "single") if k in norm),
            None,
        )
        if not scr_col or not rec_col:
            return []

        solves: List[Dict] = []
        for row in reader:
            scramble = (row.get(scr_col) or "").strip()
            raw_reco = row.get(rec_col) or ""
            try:
                time_sec = (
                    float(str(row.get(time_col) or "0").replace(",", "."))
                    if time_col
                    else 0.0
                )
            except ValueError:
                time_sec = 0.0

            if not scramble or not raw_reco:
                continue
            try:
                RubiksCube().apply_alg(scramble)
            except ValueError:
                continue

            all_tokens: List[str] = []
            for line in raw_reco.splitlines():
                moves_part = line.split("//", 1)[0].strip()
                if moves_part:
                    all_tokens.extend(parse_alg(moves_part))
            if not all_tokens:
                continue

            stm, etm = count_moves(" ".join(all_tokens))
            solves.append(
                {
                    "scramble": scramble,
                    "raw_reconstruction": raw_reco,
                    "human_time_sec": time_sec,
                    "human_stm": stm,
                    "human_etm": etm,
                }
            )
    return solves


def register_variants_from_solves(
    solves: List[Dict], db: AlgorithmDatabase
) -> Dict[str, int]:
    """Rejestruje warianty F2L/OLL/PLL wyłącznie ze zbioru treningowego."""
    added = {"F2L": 0, "OLL": 0, "PLL": 0}
    for row_idx, solve in enumerate(solves):
        cube = RubiksCube().apply_alg(solve["scramble"])
        for line in solve["raw_reconstruction"].splitlines():
            line = line.strip()
            if not line:
                continue
            moves_part, comment_part = (
                line.split("//", 1) if "//" in line else (line, "")
            )
            comment = comment_part.strip().lower()
            try:
                tokens = parse_alg(moves_part)
            except ValueError:
                break
            if not tokens:
                continue

            slots_before = {
                sl: cube.is_slot_solved(sl) for sl in ("FR", "BR", "BL", "FL")
            }
            cube.apply_alg(" ".join(tokens))
            slots_after = {
                sl: cube.is_slot_solved(sl) for sl in ("FR", "BR", "BL", "FL")
            }

            if "pair" in comment or "f2l" in comment:
                newly_solved = [
                    sl
                    for sl in ("FR", "BR", "BL", "FL")
                    if not slots_before[sl] and slots_after[sl]
                ]
                if len(newly_solved) == 1:
                    core = _strip_auf(tokens, leading=True, trailing=False)
                    if core:
                        core_str = " ".join(core)
                        conj_map = {
                            "FR": core_str,
                            "BR": f"y' {core_str} y",
                            "FL": f"y {core_str} y'",
                            "BL": f"y2 {core_str} y2",
                        }
                        if db.try_register_f2l(
                            f"reco_{row_idx}_F2L", conj_map[newly_solved[0]]
                        ):
                            added["F2L"] += 1
            elif "oll" in comment and "pll" not in comment:
                core = _strip_auf(tokens, leading=True, trailing=False)
                if core and db.try_register_oll(f"reco_{row_idx}_OLL", " ".join(core)):
                    added["OLL"] += 1
            elif "pll" in comment:
                core = _strip_auf(tokens, leading=True, trailing=True)
                if core and db.try_register_pll(f"reco_{row_idx}_PLL", " ".join(core)):
                    added["PLL"] += 1
    return added


# ==============================================================================
# 4. KOMPAKTOWE CECHY NIEZMIENNICZE WZGLĘDEM ROTACJI (70 CECH)
# ==============================================================================


def _relative_u_one_hot(state: np.ndarray) -> np.ndarray:
    """Koduje 9 naklejek warstwy U względem aktualnych centrów (54 cechy)."""
    cmap = {
        int(state[4]): 0,
        int(state[13]): 1,
        int(state[22]): 2,
        int(state[31]): 3,
        int(state[40]): 4,
        int(state[49]): 5,
    }
    rel_u = np.array([cmap[int(state[i])] for i in range(9)], dtype=np.int64)
    return np.eye(6, dtype=np.float32)[rel_u].ravel()


def extract_candidate_features(
    cube_before: RubiksCube,
    cube_after: RubiksCube,
    stage: str,
    alg: str,
) -> np.ndarray:
    """
    Tworzy 70-wymiarowy, odporny na rotacje wektor cech kandydata:
      - 54 cechy: wzorzec warstwy U przed ruchem (kolory względne względem centrów)
      -  3 cechy: etap CFOP (F2L / OLL / PLL)
      - 13 cech: STM, ETM, rotacje x/y/z, udział R/U/M, udział B/D/S/E, udział F,
                 zmiany chwytu (regripy), liczba ułożonych slotów F2L po ruchu,
                 liczba zorientowanych naklejek U po ruchu, czy ruch zaczyna się od y/U.
    """
    u_rel = _relative_u_one_hot(cube_before.state)
    stage_oh = np.array(
        [
            1.0 if stage.startswith("F2L") else 0.0,
            1.0 if stage == "OLL" else 0.0,
            1.0 if stage == "PLL" else 0.0,
        ],
        dtype=np.float32,
    )

    tokens = parse_alg(alg)
    stm, etm = count_moves(alg)
    n = max(len(tokens), 1)
    rots = sum(1 for t in tokens if t[0] in ("x", "y", "z"))
    ergo = sum(1 for t in tokens if t[0] in ("R", "U", "r", "u", "M"))
    awk = sum(1 for t in tokens if t[0] in ("B", "D", "S", "E", "b", "d"))
    f_moves = sum(1 for t in tokens if t[0] in ("F", "f"))
    regrips = sum(
        1
        for i in range(1, len(tokens))
        if (tokens[i - 1][0] in "RLrl" and tokens[i][0] in "FBfb")
        or (tokens[i - 1][0] in "FBfb" and tokens[i][0] in "RLrl")
    )

    solved_slots_after = (
        sum(1 for sl in ("FR", "BR", "BL", "FL") if cube_after.is_slot_solved(sl)) / 4.0
    )
    u_oriented_after = float(np.sum(cube_after.state[0:9] == cube_after.state[4])) / 9.0
    starts_with_y = 1.0 if (tokens and tokens[0][0] == "y") else 0.0
    starts_with_u = 1.0 if (tokens and tokens[0][0] == "U") else 0.0
    is_solved_after = 1.0 if cube_after.is_solved() else 0.0

    domain_feats = np.array(
        [
            stm / 18.0,
            etm / 18.0,
            rots / 3.0,
            ergo / n,
            awk / n,
            f_moves / n,
            regrips / n,
            solved_slots_after,
            u_oriented_after,
            starts_with_y,
            starts_with_u,
            is_solved_after,
            float(etm - stm) / 4.0,
        ],
        dtype=np.float32,
    )
    return np.concatenate([u_rel, stage_oh, domain_feats])


def _states_equal_mod_y(s1: np.ndarray, s2: np.ndarray) -> bool:
    if np.array_equal(s1, s2):
        return True
    cur = s2
    p_y = MOVE_PERMS["y"]
    for _ in range(3):
        cur = cur[p_y]
        if np.array_equal(s1, cur):
            return True
    return False


def build_imitation_groups(
    solves: List[Dict],
    controller: CFOPController,
    augment_y: bool = False,
) -> List[Tuple[np.ndarray, int]]:
    """
    Ekstrahuje grupy decyzyjne `(group_feats [K x 70], target_idx)` dla F2L (wszystkie otwarte sloty),
    OLL oraz PLL. Opcjonalnie stosuje 4x augmentację symetrią `y` (`""`, `y`, `y2`, `y'`).
    """
    groups: List[Tuple[np.ndarray, int]] = []
    y_rots = ("", "y", "y2", "y'") if augment_y else ("",)

    for solve in solves:
        for y_prefix in y_rots:
            cube = RubiksCube().apply_alg(solve["scramble"])
            if y_prefix:
                cube.apply_alg(y_prefix)
            f2l_step = 0

            for line in solve["raw_reconstruction"].splitlines():
                line = line.strip()
                if not line:
                    continue
                moves_part, comment_part = (
                    line.split("//", 1) if "//" in line else (line, "")
                )
                comment = comment_part.strip().lower()
                try:
                    raw_tokens = parse_alg(moves_part)
                except ValueError:
                    break
                if not raw_tokens:
                    continue

                if y_prefix:
                    inv_y = {"y": "y'", "y'": "y", "y2": "y2"}[y_prefix]
                    tokens = simplify_tokens(
                        parse_alg(f"{inv_y} {' '.join(raw_tokens)} {y_prefix}")
                    )
                else:
                    tokens = raw_tokens

                if not tokens:
                    continue

                cube_before = cube.copy()
                slots_before = {
                    sl: cube.is_slot_solved(sl) for sl in ("FR", "BR", "BL", "FL")
                }
                was_f2l = cube.is_f2l_solved()
                was_oll = cube.is_oll_solved()

                cube.apply_alg(" ".join(tokens))
                slots_after = {
                    sl: cube.is_slot_solved(sl) for sl in ("FR", "BR", "BL", "FL")
                }

                # 1. Etap F2L (porównanie wszystkich nieułożonych slotów naraz)
                if (
                    "pair" in comment or "f2l" in comment
                ) and cube_before.is_cross_solved():
                    newly_solved = [
                        sl
                        for sl in ("FR", "BR", "BL", "FL")
                        if not slots_before[sl] and slots_after[sl]
                    ]
                    if len(newly_solved) == 1:
                        f2l_step += 1
                        stage = f"F2L_{f2l_step}"
                        target_sl = newly_solved[0]
                        human_core = _strip_auf(tokens, leading=True, trailing=False)

                        unsolved = [
                            sl
                            for sl in ("FR", "BR", "BL", "FL")
                            if not cube_before.is_slot_solved(sl)
                        ]
                        slot_rot_to_fr = {"FR": "", "BR": "y", "BL": "y2", "FL": "y'"}
                        all_full_cands: List[str] = []
                        matched_idx = -1

                        for sl in unsolved:
                            rot = slot_rot_to_fr[sl]
                            probe = cube_before.copy().apply_alg(rot)
                            for _, cand_alg in controller.get_f2l_candidates(probe):
                                full_cand = " ".join(
                                    simplify_tokens(parse_alg(f"{rot} {cand_alg}"))
                                )
                                idx = len(all_full_cands)
                                all_full_cands.append(full_cand)

                                if sl == target_sl and matched_idx == -1:
                                    cand_core = _strip_auf(
                                        parse_alg(cand_alg),
                                        leading=True,
                                        trailing=False,
                                    )
                                    if cand_core == human_core:
                                        matched_idx = idx
                                    else:
                                        after_cand = cube_before.copy().apply_alg(
                                            full_cand
                                        )
                                        if _states_equal_mod_y(
                                            after_cand.state, cube.state
                                        ):
                                            matched_idx = idx

                        if matched_idx != -1 and len(all_full_cands) > 1:
                            group_feats = np.vstack(
                                [
                                    extract_candidate_features(
                                        cube_before,
                                        cube_before.copy().apply_alg(fc),
                                        stage,
                                        fc,
                                    )
                                    for fc in all_full_cands
                                ]
                            )
                            groups.append((group_feats, matched_idx))
                    continue

                # 2. Etap OLL oraz PLL
                stage: Optional[str] = None
                cands: List[Tuple[str, str]] = []

                if (
                    "oll" in comment
                    and "pll" not in comment
                    and was_f2l
                    and not was_oll
                ):
                    stage = "OLL"
                    cands = controller.get_oll_candidates(cube_before)
                elif "pll" in comment and was_oll and not cube_before.is_solved():
                    stage = "PLL"
                    cands = controller.get_pll_candidates(cube_before)

                if stage is not None and len(cands) > 1:
                    human_core = _strip_auf(
                        tokens, leading=True, trailing=(stage == "PLL")
                    )
                    matched_idx = -1

                    for idx, (_, cand_alg) in enumerate(cands):
                        cand_core = _strip_auf(
                            parse_alg(cand_alg), leading=True, trailing=(stage == "PLL")
                        )
                        if cand_core == human_core:
                            matched_idx = idx
                            break

                    if matched_idx == -1:
                        for idx, (_, cand_alg) in enumerate(cands):
                            after_cand = cube_before.copy().apply_alg(cand_alg)
                            if _states_equal_mod_y(after_cand.state, cube.state):
                                matched_idx = idx
                                break

                    if matched_idx != -1:
                        group_feats = np.vstack(
                            [
                                extract_candidate_features(
                                    cube_before,
                                    cube_before.copy().apply_alg(cand_alg),
                                    stage,
                                    cand_alg,
                                )
                                for _, cand_alg in cands
                            ]
                        )
                        groups.append((group_feats, matched_idx))

    return groups


# ==============================================================================
# 5. TRENING LISTWISE RANKERA (PYTORCH SOFTMAX PO GRUPIE KANDYDATÓW)
# ==============================================================================


def train_listwise_ranker(
    train_groups: List[Tuple[np.ndarray, int]],
) -> Tuple[str, Callable[[np.ndarray], np.ndarray]]:
    import torch
    import torch.nn as nn

    torch.manual_seed(42)
    in_dim = train_groups[0][0].shape[1]
    net = nn.Sequential(
        nn.Linear(in_dim, 64),
        nn.LayerNorm(64),
        nn.SiLU(),
        nn.Dropout(0.25),
        nn.Linear(64, 32),
        nn.SiLU(),
        nn.Linear(32, 1),
    )

    optimizer = torch.optim.AdamW(net.parameters(), lr=2e-3, weight_decay=2e-2)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=35)
    rng = random.Random(42)

    prepared = [
        (
            torch.tensor(feats, dtype=torch.float32),
            torch.tensor([target], dtype=torch.long),
        )
        for feats, target in train_groups
    ]

    net.train()
    for _ in range(35):
        rng.shuffle(prepared)
        for feats_t, target_t in prepared:
            optimizer.zero_grad()
            logits = net(feats_t).squeeze(-1).unsqueeze(0)
            loss = nn.functional.cross_entropy(logits, target_t)
            loss.backward()
            optimizer.step()
        scheduler.step()

    net.eval()

    def predict_scores(feats: np.ndarray) -> np.ndarray:
        with torch.no_grad():
            logits = net(torch.tensor(feats, dtype=torch.float32)).squeeze(-1)
            return torch.softmax(logits, dim=0).numpy()

    return "PyTorch Listwise Ranker", predict_scores


# ==============================================================================
# 6. SELEKTORY I BENCHMARK PORÓWNAWCZY
# ==============================================================================


def heuristic_score_matrix(feats: np.ndarray) -> np.ndarray:
    """Ocena heurystyczna bezpośrednio z wektora cech (niższy koszt ETM + rotacje = wyższy wynik)."""
    stm_norm = feats[:, -13]
    etm_norm = feats[:, -12]
    rots_norm = feats[:, -11]
    awk_ratio = feats[:, -9]
    return -(18.0 * etm_norm + 4.5 * rots_norm + 1.2 * awk_ratio + 0.5 * stm_norm)


def heuristic_selector(
    stage: str, cube: RubiksCube, cands: List[Tuple[str, str]]
) -> int:
    feats = np.vstack(
        [
            extract_candidate_features(cube, cube.copy().apply_alg(alg), stage, alg)
            for _, alg in cands
        ]
    )
    return int(np.argmax(heuristic_score_matrix(feats)))


def make_ml_selector(predict_fn: Callable[[np.ndarray], np.ndarray]):
    def selector(stage: str, cube: RubiksCube, cands: List[Tuple[str, str]]) -> int:
        feats = np.vstack(
            [
                extract_candidate_features(cube, cube.copy().apply_alg(alg), stage, alg)
                for _, alg in cands
            ]
        )
        return int(np.argmax(predict_fn(feats)))

    return selector


def evaluate_top1_accuracy(
    groups: List[Tuple[np.ndarray, int]],
    score_fn: Callable[[np.ndarray], np.ndarray],
) -> float:
    if not groups:
        return 0.0
    hits = sum(
        1
        for feats, target_idx in groups
        if int(np.argmax(score_fn(feats))) == target_idx
    )
    return 100.0 * hits / len(groups)


def run_benchmark(
    cases: List[Dict],
    smart_ctrl: SmartCFOPController,
    ml_selector_fn: Optional[Callable],
    ml_name: str,
):
    strategies = [
        ("Smart Baseline (#0)", lambda st, c, cands: 0),
        ("Smart Heurystyka", heuristic_selector),
    ]
    if ml_selector_fn is not None:
        strategies.append((f"Smart + {ml_name}", ml_selector_fn))

    print("\n" + "=" * 82)
    print(f"BENCHMARK NA ZBIORZE TESTOWYM ({len(cases)} ułożeń z reco.nz)")
    print("=" * 82)
    print(
        f"{'Strategia':<30} | {'Skuteczność':<12} | {'Śr. STM':<10} | {'Śr. ETM':<10} | {'Czas / uł.':<12}"
    )
    print("-" * 82)

    for name, sel_fn in strategies:
        solved, stms, etms = 0, [], []
        t0 = time.perf_counter()
        for item in cases:
            cube = RubiksCube().apply_alg(item["scramble"])
            res = smart_ctrl.solve(cube, selector_fn=sel_fn)
            if res["solved"]:
                solved += 1
            stms.append(res["stm"])
            etms.append(res["etm"])
        ms_per_solve = (time.perf_counter() - t0) * 1000.0 / max(len(cases), 1)
        print(
            f"{name:<30} | {solved:>4}/{len(cases):<6} | {np.mean(stms):>8.2f}   | {np.mean(etms):>8.2f}   | {ms_per_solve:>7.2f} ms"
        )

    h_stms = [c["human_stm"] for c in cases]
    h_etms = [c["human_etm"] for c in cases]
    h_times = [c["human_time_sec"] for c in cases if c["human_time_sec"] > 0]
    avg_time_str = f"{np.mean(h_times):.2f} s" if h_times else "brak danych"
    print("-" * 82)
    print(
        f"{'Człowiek (reco.nz)':<30} | {len(cases):>4}/{len(cases):<6} | {np.mean(h_stms):>8.2f}   | {np.mean(h_etms):>8.2f}   | {avg_time_str:<12}"
    )
    print("=" * 82)


# ==============================================================================
# 7. URUCHOMIENIE POTOKU
# ==============================================================================

if __name__ == "__main__":
    base_dir = os.path.dirname(os.path.abspath(__file__))
    csv_path = os.path.join(base_dir, "reco_rubik_dataset_cleaned.csv")

    print("1. Wczytywanie ułożeń z reco_rubik_dataset_cleaned.csv...")
    solves = load_clean_solves(csv_path)
    print(f"   Wczytano poprawnie: {len(solves)} ułożeń.")

    rng = random.Random(42)
    shuffled = list(solves)
    rng.shuffle(shuffled)
    split_idx = max(1, int(0.8 * len(shuffled)))
    train_solves = shuffled[:split_idx]
    test_solves = shuffled[split_idx:]

    db = AlgorithmDatabase.build_and_verify()
    added = register_variants_from_solves(train_solves, db)
    print(
        f"2. Zarejestrowano warianty (wyłącznie z Train={len(train_solves)}): {added}"
    )

    base_ctrl = CFOPController(db)
    smart_ctrl = SmartCFOPController(db)

    print("3. Budowanie zbioru treningowego (z 4x augmentacją y-symetrii)...")
    train_groups = build_imitation_groups(train_solves, base_ctrl, augment_y=True)
    test_groups = build_imitation_groups(test_solves, base_ctrl, augment_y=False)
    print(
        f"   Grupy decyzyjne: Train={len(train_groups)} (po augmentacji), Test={len(test_groups)}"
    )

    if len(train_groups) >= 10:
        print("4. Trenowanie modelu Listwise Ranker...")
        ml_name, predict_fn = train_listwise_ranker(train_groups)
        acc_train = evaluate_top1_accuracy(train_groups, predict_fn)
        acc_test = evaluate_top1_accuracy(test_groups, predict_fn)
        acc_heur = evaluate_top1_accuracy(test_groups, heuristic_score_matrix)
        print(f"   Zgodność z wyborami speedcuberów (Top-1 Accuracy):")
        print(f"     - Heurystyka:      {acc_heur:.1f}%")
        print(f"     - Listwise Ranker: {acc_test:.1f}% (Train: {acc_train:.1f}%)")

        ml_selector = make_ml_selector(predict_fn)
        run_benchmark(
            test_solves, smart_ctrl, ml_selector_fn=ml_selector, ml_name=ml_name
        )
    else:
        run_benchmark(test_solves, smart_ctrl, ml_selector_fn=None, ml_name="")
