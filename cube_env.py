"""
cube_env.py
Środowisko symulacyjne kostki Rubika 3x3x3, wielowariantowy silnik CFOP
oraz parser rekonstrukcji speedcuberskich z serwisu reco.nz (CSV).
"""

from __future__ import annotations
import csv
import os
import random
import re
import time
from collections import deque
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple
import numpy as np

# Indeksy ścian w standardowej orientacji WCA (U=Biały, R=Czerwony, F=Zielony, D=Żółty, L=Pomarańczowy, B=Niebieski)
U, R, F, D, L, B = 0, 1, 2, 3, 4, 5
FACE_NAMES = ["U", "R", "F", "D", "L", "B"]

# Rozwiązany stan bazowy (54 naklejki)
SOLVED_STATE = np.repeat(np.arange(6, dtype=np.uint8), 9)

# Podstawowe ruchy generujące do losowania (scramble)
SCRAMBLE_MOVES = [
    "U",
    "U'",
    "U2",
    "D",
    "D'",
    "D2",
    "R",
    "R'",
    "R2",
    "L",
    "L'",
    "L2",
    "F",
    "F'",
    "F2",
    "B",
    "B'",
    "B2",
]


def _build_move_permutations() -> Dict[str, np.ndarray]:
    """Buduje tablice permutacji (54,) dla ruchów WCA, rotacji oraz notacji fingertricków (np. U2', R3)."""

    def make_perm(
        face_offset: Optional[int], cycles: List[Tuple[int, int, int, int]]
    ) -> np.ndarray:
        p = np.arange(54, dtype=np.int64)
        if face_offset is not None:
            cw_map = [6, 3, 0, 7, 4, 1, 8, 5, 2]
            for dst_local, src_local in enumerate(cw_map):
                p[face_offset + dst_local] = face_offset + src_local
        for a, b, c, d in cycles:
            p[b] = a
            p[c] = b
            p[d] = c
            p[a] = d
        return p

    def compose(*perms: np.ndarray) -> np.ndarray:
        res = np.arange(54, dtype=np.int64)
        for prm in perms:
            res = res[prm]
        return res

    def invert(prm: np.ndarray) -> np.ndarray:
        inv = np.empty_like(prm)
        inv[prm] = np.arange(54, dtype=np.int64)
        return inv

    base: Dict[str, np.ndarray] = {}

    # 6 podstawowych ruchów ścian (90 st. zgodnie ze wskazówkami zegara)
    base["U"] = make_perm(0, [(18, 36, 45, 9), (19, 37, 46, 10), (20, 38, 47, 11)])
    base["D"] = make_perm(27, [(24, 15, 51, 42), (25, 16, 52, 43), (26, 17, 53, 44)])
    base["R"] = make_perm(9, [(26, 8, 45, 35), (23, 5, 48, 32), (20, 2, 51, 29)])
    base["L"] = make_perm(36, [(0, 18, 27, 53), (3, 21, 30, 50), (6, 24, 33, 47)])
    base["F"] = make_perm(18, [(6, 9, 29, 44), (7, 12, 28, 41), (8, 15, 27, 38)])
    base["B"] = make_perm(45, [(2, 36, 33, 17), (1, 39, 34, 14), (0, 42, 35, 11)])

    # Warstwy środkowe (Slice moves)
    base["M"] = make_perm(None, [(1, 19, 28, 52), (4, 22, 31, 49), (7, 25, 34, 46)])
    base["E"] = make_perm(None, [(21, 12, 48, 39), (22, 13, 49, 40), (23, 14, 50, 41)])
    base["S"] = make_perm(None, [(3, 10, 32, 43), (4, 13, 31, 40), (5, 16, 30, 37)])

    # Ruchy podwójne (wide moves)
    base["r"] = compose(base["R"], invert(base["M"]))
    base["l"] = compose(base["L"], base["M"])
    base["u"] = compose(base["U"], invert(base["E"]))
    base["d"] = compose(base["D"], base["E"])
    base["f"] = compose(base["F"], base["S"])
    base["b"] = compose(base["B"], invert(base["S"]))

    # Rotacje całej kostki
    base["x"] = compose(base["R"], invert(base["M"]), invert(base["L"]))
    base["y"] = compose(base["U"], invert(base["E"]), invert(base["D"]))
    base["z"] = compose(base["F"], base["S"], invert(base["B"]))

    # Modyfikatory: X, X', X2, X2', X3, X3' oraz aliasy Rw / 2R -> r
    perms: Dict[str, np.ndarray] = {}
    for name, p1 in base.items():
        p2 = compose(p1, p1)
        p3 = invert(p1)
        aliases = [name]
        if name in ("r", "l", "u", "d", "f", "b"):
            aliases.extend([name.upper() + "w", "2" + name.upper()])

        for al in aliases:
            perms[al] = p1
            perms[f"{al}'"] = p3
            perms[f"{al}2"] = p2
            perms[f"{al}2'"] = p2  # Fingertrick z reco.nz (np. U2', R2')
            perms[f"{al}3"] = p3  # Ruch 270 st. z reco.nz (np. R3 = R')
            perms[f"{al}3'"] = p1

    return perms


MOVE_PERMS = _build_move_permutations()


def parse_alg(alg: str) -> List[str]:
    """Parsuje ciąg ruchów WCA / reco.nz do listy znormalizowanych tokenów."""
    if not alg or not alg.strip():
        return []
    clean = alg.split("//")[0]
    clean = re.sub(r"[()\[\]]", " ", clean)
    tokens: List[str] = []
    for raw in clean.strip().split():
        if raw in MOVE_PERMS:
            tokens.append(raw)
        else:
            raise ValueError(
                f"Nieznany ruch w notacji WCA/reco.nz: '{raw}' (linia: '{alg.strip()}')"
            )
    return tokens


def invert_alg(alg: str) -> str:
    """Zwraca odwrotność sekwencji ruchów (obsługuje również U2', R3 itp.)."""
    tokens = parse_alg(alg)
    inv_tokens: List[str] = []
    for tok in reversed(tokens):
        if tok.endswith("2'"):
            inv_tokens.append(tok[:-1])  # U2' -> U2
        elif tok.endswith("2"):
            inv_tokens.append(tok)
        elif tok.endswith("3'"):
            inv_tokens.append(tok[:-2] + "'")
        elif tok.endswith("3"):
            inv_tokens.append(tok[:-1])
        elif tok.endswith("'"):
            inv_tokens.append(tok[:-1])
        else:
            inv_tokens.append(tok + "'")
    return " ".join(inv_tokens)


def count_moves(alg: str) -> Tuple[int, int]:
    """Zwraca (STM, ETM) dla podanej sekwencji ruchów."""
    tokens = parse_alg(alg)
    etm = len(tokens)
    stm = sum(1 for t in tokens if t[0] not in ("x", "y", "z"))
    return stm, etm


def _strip_auf(
    tokens: List[str], leading: bool = True, trailing: bool = False
) -> List[str]:
    """Usuwa ruchy warstwy U (AUF) z początku i/lub końca sekwencji."""
    res = list(tokens)
    if leading:
        while res and res[0].startswith("U") and not res[0].startswith("Uw"):
            res.pop(0)
    if trailing:
        while res and res[-1].startswith("U") and not res[-1].startswith("Uw"):
            res.pop()
    return res


class RubiksCube:
    """Szybka reprezentacja kostki 3x3x3 oparta o wektor NumPy (54,)."""

    def __init__(self, state: Optional[np.ndarray] = None):
        if state is None:
            self.state = SOLVED_STATE.copy()
        else:
            self.state = np.array(state, dtype=np.uint8, copy=True)

    def copy(self) -> "RubiksCube":
        return RubiksCube(self.state)

    def apply_move(self, move: str) -> "RubiksCube":
        self.state = self.state[MOVE_PERMS[move]]
        return self

    def apply_alg(self, alg: str) -> "RubiksCube":
        for tok in parse_alg(alg):
            self.state = self.state[MOVE_PERMS[tok]]
        return self

    def scramble(self, length: int = 20, rng: Optional[random.Random] = None) -> str:
        r = rng if rng is not None else random
        seq: List[str] = []
        last_axis = ""
        axis_map = {"U": "UD", "D": "UD", "R": "RL", "L": "RL", "F": "FB", "B": "FB"}
        while len(seq) < length:
            m = r.choice(SCRAMBLE_MOVES)
            if axis_map[m[0]] == last_axis:
                continue
            seq.append(m)
            last_axis = axis_map[m[0]]
        alg = " ".join(seq)
        self.apply_alg(alg)
        return alg

    def to_one_hot(self) -> np.ndarray:
        """Koduje stan kostki (54 naklejki x 6 kolorów) jako wektor 324 cech binarnych dla ML."""
        return np.eye(6, dtype=np.float32)[self.state].ravel()

    # --- Detekcja etapów CFOP (niezależna od rotacji y / x / z) ---

    def is_solved(self) -> bool:
        for f in range(6):
            face = self.state[f * 9 : (f + 1) * 9]
            if not np.all(face == face[4]):
                return False
        return True

    def is_cross_solved(self) -> bool:
        s = self.state
        cD, cF, cR, cB, cL = s[31], s[22], s[13], s[49], s[40]
        return (
            s[28] == cD
            and s[25] == cF
            and s[32] == cD
            and s[16] == cR
            and s[34] == cD
            and s[52] == cB
            and s[30] == cD
            and s[43] == cL
        )

    def is_slot_solved(self, slot: str) -> bool:
        s = self.state
        cD, cF, cR, cB, cL = s[31], s[22], s[13], s[49], s[40]
        if slot == "FR":
            return (
                s[23] == cF
                and s[12] == cR
                and s[26] == cF
                and s[15] == cR
                and s[29] == cD
            )
        if slot == "FL":
            return (
                s[21] == cF
                and s[41] == cL
                and s[24] == cF
                and s[44] == cL
                and s[27] == cD
            )
        if slot == "BR":
            return (
                s[48] == cB
                and s[14] == cR
                and s[51] == cB
                and s[17] == cR
                and s[35] == cD
            )
        if slot == "BL":
            return (
                s[50] == cB
                and s[39] == cL
                and s[53] == cB
                and s[42] == cL
                and s[33] == cD
            )
        raise ValueError(f"Nieznany slot: {slot}")

    def is_f2l_solved(self) -> bool:
        return self.is_cross_solved() and all(
            self.is_slot_solved(sl) for sl in ("FR", "FL", "BR", "BL")
        )

    def is_oll_solved(self) -> bool:
        if not self.is_f2l_solved():
            return False
        cU = self.state[4]
        return bool(np.all(self.state[0:9] == cU))


# ==============================================================================
# BAZA WIELOWARIANTOWYCH ALGORYTMÓW CFOP (F2L, OLL, PLL)
# ==============================================================================

RAW_F2L_VARIANTS: Dict[str, List[str]] = {
    "F2L_01_BasicRight": ["U R U' R'", "R' F R F'", "y' U R' U' R y"],
    "F2L_02_BasicFront": ["F' U' F", "y' U' R' U R y", "U' F' U2 F U' F' U F"],
    "F2L_03_SplitRight": ["F' U F", "y' R' U' R y", "U R U2 R' U R U' R'"],
    "F2L_04_SplitFront": [
        "R U R'",
        "U' R U' R' U2 R U' R'",
        "y' U' R' U2 R U' R' U R y",
    ],
    "F2L_05_FarRight": [
        "U' R U R' U2 R U' R'",
        "U' R U R' U R' F R F'",
        "R U' R' U2 y' R' U' R y",
    ],
    "F2L_06_FarFront": [
        "U F' U' F U2 F' U F",
        "y' U R' U' R U2 R' U R y",
        "U' R U2 R' U2 R U' R'",
    ],
    "F2L_07_ConnectedOp": [
        "U' R U2 R' U2 R U' R'",
        "U' R U2 R' U R' F R F'",
        "R' U2 R2 U R2 U R",
    ],
    "F2L_08_ConnectedOpFront": [
        "U F' U2 F U2 F' U F",
        "y' U R' U2 R U2 R' U R y",
        "r' U2 R2 U R2 U r",
    ],
    "F2L_09_FlipEdgeRight": [
        "U' R U' R' U F' U' F",
        "U' R U' R' U y' R' U' R y",
        "R U' R' U' R U R' U2 R U' R'",
    ],
    "F2L_10_FlipEdgeFront": [
        "U' R U R' U R U R'",
        "U F' U F U' R U R'",
        "y' U R' U R U' R' U' R y",
    ],
    "F2L_11_ConnectedSameRight": [
        "U' R U2 R' U F' U' F",
        "U' R U2 R' U y' R' U' R y",
        "y' R U2 R2 U' R2 U' R' y",
    ],
    "F2L_12_ConnectedSameFront": [
        "R U' R' U R U' R' U2 R U' R'",
        "U F' U2 F U' R U R'",
        "y' U R' U2 R U' R' U' R y",
    ],
    "F2L_13_CornerDownEdgeUp1": [
        "U' R U' R' U R U R'",
        "R U' R' U R U' R'",
        "y' U R' U R U' R' U' R y",
    ],
    "F2L_14_CornerDownEdgeUp2": ["U' R U R' U' R U R'", "y' U R' U' R U R' U' R y"],
    "F2L_15_CornerDownEdgeUp3": [
        "R U R' U' R U R' U' R U R'",
        "R' D' R U' R' D R U R U' R'",
        "U R U' R' U' F' U F",
    ],
    "F2L_16_CornerDownEdgeUp4": [
        "R U' R' U2 F' U' F",
        "R U' R' U2 y' R' U' R y",
        "U' R' F R F' R U' R'",
    ],
    "F2L_17_CornerWhiteUp1": ["R U2 R' U' R U R'", "y' R' U2 R U R' U' R y"],
    "F2L_18_CornerWhiteUp2": [
        "y' R' U2 R U R' U' R y",
        "F' U2 F U F' U' F",
        "R U2 R' U' R U R' U2 R U' R'",
    ],
    "F2L_19_CornerWhiteUp3": ["U R U2 R' U R U' R'", "U R U2 R' U' F' U F"],
    "F2L_20_CornerWhiteUp4": ["U' F' U2 F U' F' U F", "y' U' R' U2 R U' R' U R y"],
    "F2L_21_CornerWhiteUp5": ["U2 R U R' U R U' R'", "R B U2 B' R'"],
    "F2L_22_CornerWhiteUp6": ["U2 F' U' F U' F' U F", "y' U2 R' U' R U' R' U R y"],
    "F2L_23_CornerWhiteUp7": [
        "U2 R2 U2 R' U' R U' R2",
        "U R U' R' U' R U' R' U R U' R'",
    ],
    "F2L_24_CornerWhiteUp8": ["U' R U2 R' U F' U' F", "F U R U' R' F' R U' R'"],
    "F2L_25_EdgeInSlot1": [
        "U' R' F R F' R U R'",
        "R' F' R U R U' R' F",
        "U' F' U F U R U' R'",
    ],
    "F2L_26_EdgeInSlot2": [
        "U R U' R' U' F' U F",
        "U R U' R' F R' F' R",
        "U R U' R' y' U' R' U R y",
    ],
    "F2L_27_EdgeInSlot3": ["R U' R' U R U' R'", "R U' R' U' R U R' U' R U R'"],
    "F2L_28_EdgeInSlot4": ["R U R' U' F R' F' R", "y' R' U' R U R' U' R y"],
    "F2L_29_EdgeInSlot5": ["R' F R F' R' F R F'", "U' R U R' U2 R U' R' U R U' R'"],
    "F2L_30_EdgeInSlot6": ["R U R' U' R U R'", "R' F R F' U R U' R'"],
    "F2L_31_BothInSlot1": [
        "U' R' F R F' R U' R'",
        "R U' R' U y' R' U R y",
        "R U' R' F' U2 F",
    ],
    "F2L_32_BothInSlot2": [
        "R U R' U' R U R' U' R U R'",
        "U R U' R' U R U' R' U R U' R'",
    ],
    "F2L_33_BothInSlot3": ["U' R U' R' U2 R U' R'", "U' R U' R' U R' F R F'"],
    "F2L_34_BothInSlot4": ["U R U R' U2 R U R'", "U' R U2 R' U R U R'"],
    "F2L_35_BothInSlot5": ["U' R U R' U F' U' F", "U2 R U' R' U' F' U' F"],
    "F2L_36_BothInSlot6": ["U F' U' F U' R U R'", "U2 F' U F U R U R'"],
    "F2L_37_FlippedPairInSlot": [
        "R U' R' d R' U2 R U2 R' U R y'",
        "R2 U2 F R2 F' U2 R' U R'",
        "R U' R' U' R U R' U2 R U' R' U R U' R'",
    ],
    "F2L_38_CornerTwist1": [
        "R U' R' U' R U R' U2 R U' R'",
        "R2 U2 R' U' R U' R' U2 R'",
    ],
    "F2L_39_CornerTwist2": ["R U' R' U R U2 R' U R U' R'", "R U2 R U R' U R U2 R2"],
    "F2L_40_CornerTwistEdgeFlip1": [
        "R U' R' F R U R' U' F' R U' R'",
        "r U' r' U2 r U r' R U R'",
    ],
    "F2L_41_CornerTwistEdgeFlip2": [
        "R U R' U' R U' R' U2 y' R' U' R y",
        "R F U R U' R' F' U' R'",
    ],
}

RAW_OLL_VARIANTS: Dict[str, List[str]] = {
    "OLL_21_H": [
        "R U2 R' U' R U R' U' R U' R'",
        "F R U R' U' R U R' U' R U R' U' F'",
        "R U R' U R U' R' U R U2 R'",
    ],
    "OLL_22_Pi": ["R U2 R2 U' R2 U' R2 U2 R", "f R U R' U' f' F R U R' U' F'"],
    "OLL_23_U": ["R2 D R' U2 R D' R' U2 R'", "R2 D' R U2 R' D R U2 R"],
    "OLL_24_T": ["r U R' U' r' F R F'", "R U R D R' U' R D' R2"],
    "OLL_25_L": ["F' r U R' U' r' F R", "R' F' L' F R F' L F"],
    "OLL_26_AntiSune": ["R U2 R' U' R U' R'", "L' U' L U' L' U2 L"],
    "OLL_27_Sune": ["R U R' U R U2 R'", "L' U2 L U L' U L"],
    "OLL_31": ["R' U' F U R U' R' F' R", "S' L' U' L U L F' L' f"],
    "OLL_32": ["L U F' U' L' U L F L'", "R U B' U' R' U R B R'"],
    "OLL_33": ["R U R' U' R' F R F'", "F R U' R' U' R U R' F'"],
    "OLL_37": ["F R' F' R U R U' R'", "F R U' R' U' R U R' F'"],
    "OLL_43": ["F' U' L' U L F", "R' U' F' U F R"],
    "OLL_44": ["F U R U' R' F'", "f R U R' U' f'"],
    "OLL_45": ["F R U R' U' F'", "f U R U' R' f'"],
    "OLL_48": ["F R U R' U' R U R' U' F'", "f U R U' R' U R U' R' f'"],
    "OLL_51": ["F U R U' R' U R U' R' F'", "f R U R' U' R U R' U' f'"],
    "OLL_52": ["R U R' U R U' B U' B' R'", "R' F' U' F U' R U R' U R"],
    "OLL_55": ["R' F R U R U' R2 F' R2 U' R' U R U R'", "R U2 R2 U' R U' R' U2 F R F'"],
    "OLL_56": ["r' U' r U' R' U R U' R' U R r' U r", "F R U R' U' R F' r U R' U' r'"],
    "OLL_57": ["R U R' U' M' U R U' r'", "M' U M' U M' U2 M U M U M"],
}

RAW_PLL_VARIANTS: Dict[str, List[str]] = {
    "PLL_Ua": [
        "R2 U' R' U' R U R U R U' R",
        "M2 U M U2 M' U M2",
        "R' U R' U' R' U' R' U R U R2",
    ],
    "PLL_Ub": [
        "R2 U R U R' U' R' U' R' U R'",
        "M2 U' M U2 M' U' M2",
    ],
    "PLL_H": ["M2 U M2 U2 M2 U M2"],
    "PLL_Z": ["M' U M2 U M2 U M' U2 M2"],
    "PLL_Aa": ["x R' U R' D2 R U' R' D2 R2 x'"],
    "PLL_Ab": ["x' R U' R D2 R' U R D2 R2 x"],
    "PLL_E": ["x' R U' R' D R U R' D' R U R' D R U' R' D' x"],
    "PLL_T": ["R U R' U' R' F R2 U' R' U' R U R' F'"],
    "PLL_F": ["R' U' F' R U R' U' R' F R2 U' R' U' R U R' U R"],
    "PLL_Ja": ["R' U L' U2 R U' R' U2 R L"],
    "PLL_Jb": ["R U R' F' R U R' U' R' F R2 U' R'"],
    "PLL_Ra": ["R U' R' U' R U R D R' U' R D' R' U2 R'"],
    "PLL_Rb": ["R' U2 R U2 R' F R U R' U' R' F' R2"],
    "PLL_Y": ["F R U' R' U' R U R' F' R U R' U' R' F R F'"],
    "PLL_V": ["R' U R' U' R D' R' D R' U D' R2 U' R2 D R2"],
    "PLL_Na": ["R U R' U R U R' F' R U R' U' R' F R2 U' R' U2 R U' R'"],
    "PLL_Nb": ["R' U R U' R' F' U' F R U R' F R' F' R U' R"],
    "PLL_Ga": ["R2 U R' U R' U' R U' R2 U' D R' U R D'"],
    "PLL_Gb": ["D R' U' R U D' R2 U R' U R U' R U' R2"],
    "PLL_Gc": ["R2 U' R U' R U R' U R2 U D' R U' R' D"],
    "PLL_Gd": ["D' R U R' U' D R2 U' R U' R' U R' U R2"],
}


# ==============================================================================
# EKSTRAKTORY SYGNATUR STANU DLA F2L, OLL I PLL
# ==============================================================================


def _relative_colors(state: np.ndarray) -> Dict[int, int]:
    return {
        int(state[4]): 0,
        int(state[13]): 1,
        int(state[22]): 2,
        int(state[31]): 3,
        int(state[40]): 4,
        int(state[49]): 5,
    }


def get_pll_signature(state: np.ndarray) -> Tuple[int, ...]:
    cmap = _relative_colors(state)
    ring = [18, 19, 20, 9, 10, 11, 45, 46, 47, 36, 37, 38]
    return tuple(cmap[int(state[i])] for i in ring)


def get_oll_signature(state: np.ndarray) -> Tuple[bool, ...]:
    cU = state[4]
    u_layer = [0, 1, 2, 3, 5, 6, 7, 8, 18, 19, 20, 9, 10, 11, 45, 46, 47, 36, 37, 38]
    return tuple(bool(state[i] == cU) for i in u_layer)


_F2L_CORNER_SLOTS = [(8, 20, 9), (6, 38, 18), (0, 47, 36), (2, 11, 45), (29, 26, 15)]
_F2L_EDGE_SLOTS = [(7, 19), (5, 10), (1, 46), (3, 37), (23, 12)]


def get_f2l_fr_signature(state: np.ndarray) -> Optional[Tuple[int, ...]]:
    cmap = _relative_colors(state)
    target_corner = {3, 2, 1}
    target_edge = {2, 1}

    c_sig = None
    for idx, triple in enumerate(_F2L_CORNER_SLOTS):
        cols = [cmap[int(state[i])] for i in triple]
        if set(cols) == target_corner:
            c_sig = (idx, cols[0], cols[1], cols[2])
            break

    e_sig = None
    for idx, pair in enumerate(_F2L_EDGE_SLOTS):
        cols = [cmap[int(state[i])] for i in pair]
        if set(cols) == target_edge:
            e_sig = (idx, cols[0], cols[1])
            break

    if c_sig is None or e_sig is None:
        return None
    return c_sig + e_sig


# ==============================================================================
# BAZA ALGORYTMÓW + INTEGRACJA Z DANYMI RECO.NZ (CSV)
# ==============================================================================


@dataclass
class AlgorithmDatabase:
    """Samoweryfikująca się baza wariantów algorytmów CFOP."""

    f2l_table: Dict[Tuple[int, ...], List[Tuple[str, str]]] = field(
        default_factory=dict
    )
    oll_table: Dict[Tuple[bool, ...], List[Tuple[str, str]]] = field(
        default_factory=dict
    )
    pll_table: Dict[Tuple[int, ...], List[Tuple[str, str]]] = field(
        default_factory=dict
    )

    def try_register_f2l(self, label: str, alg: str) -> bool:
        try:
            test = RubiksCube().apply_alg(invert_alg(alg))
        except ValueError:
            return False
        if (
            test.is_cross_solved()
            and test.is_slot_solved("FL")
            and test.is_slot_solved("BR")
            and test.is_slot_solved("BL")
            and not test.is_slot_solved("FR")
        ):
            sig = get_f2l_fr_signature(test.state)
            if sig is not None:
                self.f2l_table.setdefault(sig, [])
                if not any(a == alg for _, a in self.f2l_table[sig]):
                    self.f2l_table[sig].append((label, alg))
                    return True
        return False

    def try_register_oll(self, label: str, alg: str) -> bool:
        added = False
        y_conjs = [
            ("", "", ""),
            ("_y", "y", "y'"),
            ("_y2", "y2", "y2"),
            ("_y'", "y'", "y"),
        ]
        for suffix, pre_y, post_y in y_conjs:
            conj_alg = " ".join(x for x in (pre_y, alg, post_y) if x)
            try:
                test = RubiksCube().apply_alg(invert_alg(conj_alg))
            except ValueError:
                continue
            if test.is_f2l_solved() and not test.is_oll_solved():
                sig = get_oll_signature(test.state)
                self.oll_table.setdefault(sig, [])
                if not any(a == conj_alg for _, a in self.oll_table[sig]):
                    self.oll_table[sig].append((f"{label}{suffix}", conj_alg))
                    added = True
        return added

    def try_register_pll(self, label: str, alg: str) -> bool:
        added = False
        y_conjs = [
            ("", "", ""),
            ("_y", "y", "y'"),
            ("_y2", "y2", "y2"),
            ("_y'", "y'", "y"),
        ]
        for suffix, pre_y, post_y in y_conjs:
            conj_alg = " ".join(x for x in (pre_y, alg, post_y) if x)
            try:
                test = RubiksCube().apply_alg(invert_alg(conj_alg))
            except ValueError:
                continue
            if test.is_oll_solved() and not test.is_solved():
                sig = get_pll_signature(test.state)
                self.pll_table.setdefault(sig, [])
                if not any(a == conj_alg for _, a in self.pll_table[sig]):
                    self.pll_table[sig].append((f"{label}{suffix}", conj_alg))
                    added = True
        return added

    @classmethod
    def build_and_verify(cls) -> "AlgorithmDatabase":
        db = cls()
        for name, variants in RAW_PLL_VARIANTS.items():
            for idx, alg in enumerate(variants):
                db.try_register_pll(f"{name}_v{idx + 1}", alg)
        for name, variants in RAW_OLL_VARIANTS.items():
            for idx, alg in enumerate(variants):
                db.try_register_oll(f"{name}_v{idx + 1}", alg)
        for name, variants in RAW_F2L_VARIANTS.items():
            for idx, alg in enumerate(variants):
                db.try_register_f2l(f"{name}_v{idx + 1}", alg)
        return db


def load_reconz_csv(csv_path: str, db: AlgorithmDatabase) -> Dict:
    """
    Wczytuje oczyszczony plik CSV z reco.nz (kolumny: scramble, time_sec, raw_reconstruction),
    wyodrębnia warianty F2L/OLL/PLL stosowane przez zawodników do bazy `db`
    oraz zwraca listę zwalidowanych ułożeń do benchmarku (AI vs Speedcuberzy).
    """
    benchmark_cases: List[Dict] = []
    added_counts = {"F2L": 0, "OLL": 0, "PLL": 0}
    parsed_rows = 0

    with open(csv_path, mode="r", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        for row_idx, row in enumerate(reader):
            scramble = (row.get("scramble") or "").strip()
            raw_reco = row.get("raw_reconstruction") or ""
            try:
                time_sec = float(row.get("time_sec") or 0.0)
            except ValueError:
                time_sec = 0.0

            if not scramble or not raw_reco:
                continue

            try:
                cube = RubiksCube().apply_alg(scramble)
            except ValueError:
                continue

            parsed_rows += 1
            all_reco_tokens: List[str] = []

            for line in raw_reco.splitlines():
                line = line.strip()
                if not line:
                    continue

                if "//" in line:
                    moves_part, comment_part = line.split("//", 1)
                else:
                    moves_part, comment_part = line, ""

                comment = comment_part.strip().lower()
                try:
                    tokens = parse_alg(moves_part)
                except ValueError:
                    continue

                if not tokens:
                    continue

                all_reco_tokens.extend(tokens)
                slots_before = {
                    sl: cube.is_slot_solved(sl) for sl in ("FR", "BR", "BL", "FL")
                }
                cube.apply_alg(" ".join(tokens))
                slots_after = {
                    sl: cube.is_slot_solved(sl) for sl in ("FR", "BR", "BL", "FL")
                }

                # 1. Ekstrakcja wariantów F2L z kroków parowania
                if "pair" in comment or "f2l" in comment:
                    newly_solved = [
                        sl
                        for sl in ("FR", "BR", "BL", "FL")
                        if not slots_before[sl] and slots_after[sl]
                    ]
                    if len(newly_solved) == 1:
                        target_sl = newly_solved[0]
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
                                f"reco_r{row_idx}_F2L", conj_map[target_sl]
                            ):
                                added_counts["F2L"] += 1

                # 2. Ekstrakcja wariantów OLL
                elif "oll" in comment and "pll" not in comment:
                    core = _strip_auf(tokens, leading=True, trailing=False)
                    if core:
                        if db.try_register_oll(f"reco_r{row_idx}_OLL", " ".join(core)):
                            added_counts["OLL"] += 1

                # 3. Ekstrakcja wariantów PLL
                elif "pll" in comment:
                    core = _strip_auf(tokens, leading=True, trailing=True)
                    if core:
                        if db.try_register_pll(f"reco_r{row_idx}_PLL", " ".join(core)):
                            added_counts["PLL"] += 1

            stm, etm = count_moves(" ".join(all_reco_tokens))
            benchmark_cases.append(
                {
                    "scramble": scramble,
                    "human_time_sec": time_sec,
                    "human_stm": stm,
                    "human_etm": etm,
                }
            )

    return {
        "parsed_rows": parsed_rows,
        "added_variants": added_counts,
        "benchmark_cases": benchmark_cases,
    }


# ==============================================================================
# SILNIK ROZWIĄZUJĄCY CFOP Z OBSŁUGĄ WIELU WARIANTÓW
# ==============================================================================


class CFOPController:
    """
    Sterownik procesu układania CFOP.
    Pozwala podpiąć dowolną strategię wyboru wariantu (Baseline, Heurystyka, XGBoost, PyTorch).
    """

    def __init__(self, db: Optional[AlgorithmDatabase] = None):
        self.db = db if db is not None else AlgorithmDatabase.build_and_verify()
        self._cross_moves = [
            "D",
            "D'",
            "D2",
            "U",
            "U'",
            "U2",
            "R",
            "R'",
            "R2",
            "L",
            "L'",
            "L2",
            "F",
            "F'",
            "F2",
            "B",
            "B'",
            "B2",
        ]

    def solve_cross(self, cube: RubiksCube) -> List[str]:
        if cube.is_cross_solved():
            return []

        cD, cF, cR, cB, cL = (
            cube.state[31],
            cube.state[22],
            cube.state[13],
            cube.state[49],
            cube.state[40],
        )

        def partial_key(s: np.ndarray, check_all: bool) -> Tuple:
            targets = (
                [(cD, cF), (cD, cR), (cD, cB), (cD, cL)]
                if check_all
                else [(cD, cF), (cD, cR)]
            )
            edge_positions = [
                (28, 25),
                (32, 16),
                (34, 52),
                (30, 43),
                (7, 19),
                (5, 10),
                (1, 46),
                (3, 37),
                (23, 12),
                (21, 41),
                (48, 14),
                (50, 39),
            ]
            res = []
            for t1, t2 in targets:
                for p1, p2 in edge_positions:
                    v1, v2 = s[p1], s[p2]
                    if v1 == t1 and v2 == t2:
                        res.append((p1, p2))
                        break
                    if v1 == t2 and v2 == t1:
                        res.append((p2, p1))
                        break
            return tuple(res)

        def bfs_goal(start: RubiksCube, goal_fn, check_all: bool) -> List[str]:
            if goal_fn(start.state):
                return []
            visited = {partial_key(start.state, check_all)}
            q = deque([(start.state, [])])
            while q:
                st, path = q.popleft()
                last_f = path[-1][0] if path else ""
                for m in self._cross_moves:
                    if m[0] == last_f:
                        continue
                    nxt = st[MOVE_PERMS[m]]
                    npath = path + [m]
                    if goal_fn(nxt):
                        return npath
                    k = partial_key(nxt, check_all)
                    if k not in visited:
                        visited.add(k)
                        q.append((nxt, npath))
            return []

        p1 = bfs_goal(
            cube,
            lambda s: s[28] == cD and s[25] == cF and s[32] == cD and s[16] == cR,
            check_all=False,
        )
        c1 = cube.copy().apply_alg(" ".join(p1))
        p2 = bfs_goal(
            c1,
            lambda s: (
                s[28] == cD
                and s[25] == cF
                and s[32] == cD
                and s[16] == cR
                and s[34] == cD
                and s[52] == cB
                and s[30] == cD
                and s[43] == cL
            ),
            check_all=True,
        )
        return p1 + p2

    def get_f2l_candidates(self, cube: RubiksCube) -> List[Tuple[str, str]]:
        if cube.is_slot_solved("FR"):
            return [("F2L_Skip", "")]

        for auf in ("", "U", "U'", "U2"):
            probe = cube.copy().apply_alg(auf)
            sig = get_f2l_fr_signature(probe.state)
            if sig is not None and sig in self.db.f2l_table:
                prefix = f"{auf} " if auf else ""
                return [
                    (lbl, f"{prefix}{alg}".strip())
                    for lbl, alg in self.db.f2l_table[sig]
                ]

        return [("F2L_Constructive", self._constructive_fr_fallback(cube))]

    def _constructive_fr_fallback(self, cube: RubiksCube) -> str:
        """Gwarantowany solver slotu FR oparty o BFS na triggerach F2L."""
        work = cube.copy()
        prefix_moves: List[str] = []
        cmap = _relative_colors(work.state)
        target_c = {3, 2, 1}
        target_e = {2, 1}

        def do_prefix(alg: str):
            if alg:
                work.apply_alg(alg)
                prefix_moves.extend(parse_alg(alg))

        # Wyjmij narożnik DFR lub krawędź FR na warstwę U, jeśli utknęły w innych nieułożonych slotach
        slot_extractors = [
            ("FL", (27, 44, 24), (21, 41), "L' U L"),
            ("BL", (33, 53, 42), (50, 39), "L U' L'"),
            ("BR", (35, 17, 51), (48, 14), "R' U' R"),
        ]
        for _ in range(4):
            extracted = False
            for sl, c_idxs, e_idxs, ext_alg in slot_extractors:
                if work.is_slot_solved(sl):
                    continue
                c_cols = {cmap[int(work.state[i])] for i in c_idxs}
                e_cols = {cmap[int(work.state[i])] for i in e_idxs}
                if c_cols == target_c or e_cols == target_e:
                    do_prefix(ext_alg)
                    extracted = True
                    break
            if not extracted:
                break

        if work.is_slot_solved("FR"):
            return " ".join(prefix_moves)

        # BFS po makro-triggerach zachowujących Cross + pozostałe 3 sloty F2L
        macros = [
            "U",
            "U'",
            "U2",
            "R U R'",
            "R U' R'",
            "R U2 R'",
            "F' U' F",
            "F' U F",
            "F' U2 F",
        ]
        start_sig = get_f2l_fr_signature(work.state)
        visited = {start_sig}
        q = deque([(work, [])])

        while q:
            cur_cube, path = q.popleft()
            for mac in macros:
                if path and path[-1].startswith("U") and mac.startswith("U"):
                    continue
                nxt_cube = cur_cube.copy().apply_alg(mac)
                npath = path + [mac]
                if nxt_cube.is_slot_solved("FR"):
                    all_toks = prefix_moves + parse_alg(" ".join(npath))
                    return " ".join(all_toks)
                sig = get_f2l_fr_signature(nxt_cube.state)
                if sig is not None and sig not in visited:
                    visited.add(sig)
                    q.append((nxt_cube, npath))

        return " ".join(prefix_moves)

    def get_oll_candidates(self, cube: RubiksCube) -> List[Tuple[str, str]]:
        if cube.is_oll_solved():
            return [("OLL_Skip", "")]

        for auf in ("", "U", "U'", "U2"):
            probe = cube.copy().apply_alg(auf)
            sig = get_oll_signature(probe.state)
            if sig in self.db.oll_table:
                prefix = f"{auf} " if auf else ""
                return [
                    (lbl, f"{prefix}{alg}".strip())
                    for lbl, alg in self.db.oll_table[sig]
                ]

        # 2-Look OLL fallback (orientacja krawędzi -> OCLL z bazy)
        work = cube.copy()
        seq: List[str] = []
        cU = work.state[4]

        def top_edges_oriented(st: np.ndarray) -> List[bool]:
            # [UB=1, UR=5, UF=7, UL=3]
            return [st[1] == cU, st[5] == cU, st[7] == cU, st[3] == cU]

        eo = top_edges_oriented(work.state)
        if sum(eo) == 0:
            alg = "F R U R' U' F' f R U R' U' f'"
            work.apply_alg(alg)
            seq.extend(parse_alg(alg))
        elif sum(eo) == 2:
            if (eo[0] and eo[2]) or (eo[1] and eo[3]):
                if eo[0] and eo[2]:
                    work.apply_alg("U")
                    seq.append("U")
                alg = "F R U R' U' F'"
                work.apply_alg(alg)
                seq.extend(parse_alg(alg))
            else:
                for _ in range(4):
                    eo_now = top_edges_oriented(work.state)
                    if eo_now[1] and eo_now[2]:
                        break
                    work.apply_alg("U")
                    seq.append("U")
                alg = "f R U R' U' f'"
                work.apply_alg(alg)
                seq.extend(parse_alg(alg))

        if work.is_oll_solved():
            return [("2Look_OLL_Skip", " ".join(seq))]

        for auf in ("", "U", "U'", "U2"):
            probe = work.copy().apply_alg(auf)
            sig = get_oll_signature(probe.state)
            if sig in self.db.oll_table:
                prefix = f"{auf} " if auf else ""
                return [
                    (
                        f"2Look_{lbl}",
                        " ".join(seq + parse_alg(f"{prefix}{alg}".strip())),
                    )
                    for lbl, alg in self.db.oll_table[sig]
                ]

        return [("OLL_Fallback", " ".join(seq))]

    def get_pll_candidates(self, cube: RubiksCube) -> List[Tuple[str, str]]:
        """Zwraca listę wariantów 1-look PLL (oraz 2-look PLL fallback gwarantujący 100% ułożeń)."""
        if cube.is_solved():
            return [("PLL_Skip", "")]

        for auf in ("U", "U'", "U2"):
            if cube.copy().apply_alg(auf).is_solved():
                return [(f"AUF_{auf}", auf)]

        results: List[Tuple[str, str]] = []
        for pre_auf in ("", "U", "U'", "U2"):
            probe = cube.copy().apply_alg(pre_auf)
            sig = get_pll_signature(probe.state)
            if sig in self.db.pll_table:
                for lbl, alg in self.db.pll_table[sig]:
                    after = probe.copy().apply_alg(alg)
                    post_auf = ""
                    for p_auf in ("", "U", "U'", "U2"):
                        if after.copy().apply_alg(p_auf).is_solved():
                            post_auf = p_auf
                            break
                    full_parts = [x for x in (pre_auf, alg, post_auf) if x]
                    results.append((lbl, " ".join(full_parts)))
                if results:
                    return results

        # 2-look PLL fallback (CPLL -> EPLL), gwarantuje 100% rozwiązania dowolnego przypadku
        work = cube.copy()
        seq: List[str] = []

        def corners_permuted(st: np.ndarray) -> bool:
            return (
                st[18] == st[20]
                and st[9] == st[11]
                and st[45] == st[47]
                and st[36] == st[38]
            )

        if not corners_permuted(work.state):
            headlights_found = False
            for auf in ("", "U", "U'", "U2"):
                test = work.copy().apply_alg(auf)
                if test.state[36] == test.state[38]:
                    if auf:
                        work.apply_alg(auf)
                        seq.append(auf)
                    t_perm = "R U R' U' R' F R2 U' R' U' R U R' F'"
                    work.apply_alg(t_perm)
                    seq.extend(parse_alg(t_perm))
                    headlights_found = True
                    break
            if not headlights_found:
                y_perm = "F R U' R' U' R U R' F' R U R' U' R' F R F'"
                work.apply_alg(y_perm)
                seq.extend(parse_alg(y_perm))

        for pre_auf in ("", "U", "U'", "U2"):
            probe = work.copy().apply_alg(pre_auf)
            if probe.is_solved():
                return [("2Look_PLL_Solved", " ".join(seq + parse_alg(pre_auf)))]
            sig = get_pll_signature(probe.state)
            if sig in self.db.pll_table:
                for lbl, alg in self.db.pll_table[sig]:
                    after = probe.copy().apply_alg(alg)
                    for p_auf in ("", "U", "U'", "U2"):
                        if after.copy().apply_alg(p_auf).is_solved():
                            full_toks = (
                                seq
                                + parse_alg(pre_auf)
                                + parse_alg(alg)
                                + parse_alg(p_auf)
                            )
                            return [(f"2Look_{lbl}", " ".join(full_toks))]

        return [("PLL_Unresolved", " ".join(seq))]

    def solve(self, cube: RubiksCube, selector_fn=None) -> Dict:
        if selector_fn is None:
            selector_fn = lambda stage, st, cands: 0

        work = cube.copy()
        full_moves: List[str] = []
        decisions: List[Dict] = []

        cross_seq = self.solve_cross(work)
        if cross_seq:
            work.apply_alg(" ".join(cross_seq))
            full_moves.extend(cross_seq)

        for step_idx in range(4):
            if work.is_f2l_solved():
                break
            rot_map = [("FR", ""), ("BR", "y"), ("BL", "y2"), ("FL", "y'")]
            for sl, rot in rot_map:
                if not work.is_slot_solved(sl):
                    if rot:
                        work.apply_alg(rot)
                        full_moves.append(rot)
                    break

            cands = self.get_f2l_candidates(work)
            chosen_idx = (
                selector_fn(f"F2L_{step_idx + 1}", work, cands) if len(cands) > 1 else 0
            )
            lbl, alg = cands[chosen_idx]
            if alg:
                work.apply_alg(alg)
                full_moves.extend(parse_alg(alg))
            decisions.append(
                {
                    "stage": f"F2L_{step_idx + 1}",
                    "chosen": lbl,
                    "num_options": len(cands),
                }
            )

        if not work.is_oll_solved():
            cands = self.get_oll_candidates(work)
            chosen_idx = selector_fn("OLL", work, cands) if len(cands) > 1 else 0
            lbl, alg = cands[chosen_idx]
            if alg:
                work.apply_alg(alg)
                full_moves.extend(parse_alg(alg))
            decisions.append({"stage": "OLL", "chosen": lbl, "num_options": len(cands)})

        if not work.is_solved():
            cands = self.get_pll_candidates(work)
            chosen_idx = selector_fn("PLL", work, cands) if len(cands) > 1 else 0
            lbl, alg = cands[chosen_idx]
            if alg:
                work.apply_alg(alg)
                full_moves.extend(parse_alg(alg))
            decisions.append({"stage": "PLL", "chosen": lbl, "num_options": len(cands)})

        solution_str = " ".join(full_moves)
        stm, etm = count_moves(solution_str)
        return {
            "solved": work.is_solved(),
            "solution": solution_str,
            "stm": stm,
            "etm": etm,
            "decisions": decisions,
        }


# ==============================================================================
# TEST JEDNOSTKOWY I WERYFIKACJA INTEGRACJI Z RECO.NZ
# ==============================================================================

if __name__ == "__main__":
    CSV_FILENAME = os.path.join(
        os.path.dirname(__file__), "reco_rubik_dataset_cleaned.csv"
    )

    db = AlgorithmDatabase.build_and_verify()
    print(
        f"Baza startowa: F2L={sum(len(v) for v in db.f2l_table.values())}, "
        f"OLL={sum(len(v) for v in db.oll_table.values())}, "
        f"PLL={sum(len(v) for v in db.pll_table.values())} wariantów."
    )

    if os.path.exists(CSV_FILENAME):
        reco_info = load_reconz_csv(CSV_FILENAME, db)
        print(f"Wczytano z '{CSV_FILENAME}': {reco_info['parsed_rows']} ułożeń.")
        print(f"Nowe unikalne warianty dodane z reco.nz: {reco_info['added_variants']}")
    else:
        print(f"(Brak pliku '{CSV_FILENAME}' w katalogu — pomijam import z CSV)")

    controller = CFOPController(db)
    rng = random.Random(42)
    solved_count, stms, etms = 0, [], []
    t0 = time.perf_counter()

    for _ in range(100):
        cube = RubiksCube()
        cube.scramble(20, rng=rng)
        res = controller.solve(cube)
        if res["solved"]:
            solved_count += 1
        stms.append(res["stm"])
        etms.append(res["etm"])

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    print(f"\nTest Baseline CFOP (100 losowych kostek):")
    print(f"  Skuteczność: {solved_count}/100 ({solved_count}%)")
    print(f"  Średnia STM: {np.mean(stms):.2f} (std: {np.std(stms):.2f})")
    print(f"  Średnia ETM: {np.mean(etms):.2f} (std: {np.std(etms):.2f})")
    print(f"  Czas obliczeń: {elapsed_ms / 100:.2f} ms / ułożenie")
