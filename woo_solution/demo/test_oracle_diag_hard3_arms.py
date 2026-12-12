"""oracle-diag-hard3 candidate arms, all children of `cand_hc_combo_v113`.

Single-lever arms (parent plus exactly ONE default-OFF flag turned on):
  * cand_hc_combo_v113_fa  : item B far-alias suppression (`far_alias_suppress_enabled`)
  * cand_hc_combo_v113_lod : item C deterministic latency-order work budget (`nflb_latency_order_deterministic_enabled`)
  * cand_hc_combo_v113_l1  : L1 replan continuity (`nflb_replan_continuity_enabled`)
  * cand_hc_combo_v113_l2  : L2 near-stop merge (`nflb_near_stop_merge_enabled`)
  * cand_hc_combo_v113_l3  : L3 turn-aware leg cost (`nflb_turn_aware_leg_cost_enabled`, K = code default 1.6 s/rad)
Integrated arms (parent plus exactly the listed flags):
  * cand_hc_combo_v113_rel1     : B + L1 + L2 + L3
  * cand_hc_combo_v113_rel1_lod : rel1 + C
Promotion candidate (only levers with zero replay losses; L1 and L3 excluded):
  * cand_hc_combo_v113_clean    : B + C + L2
Paired GPU check of the fixed L1 against clean (exactly clean + L1, still no L3):
  * cand_hc_combo_v113_clean_l1 : B + C + L2 + L1

No speed lever (scan_w, max_w, env) and no other override may differ from the parent arm.
"""

import json
import unittest
from pathlib import Path

DEMO_DIR = Path(__file__).resolve().parent
ARMS_JSON = DEMO_DIR.parents[2] / "arms_hc_combo.json"
FA = "far_alias_suppress_enabled"
LOD = "nflb_latency_order_deterministic_enabled"
L1 = "nflb_replan_continuity_enabled"
L2 = "nflb_near_stop_merge_enabled"
L3 = "nflb_turn_aware_leg_cost_enabled"
CHILDREN = {
    "cand_hc_combo_v113_fa": (FA,),
    "cand_hc_combo_v113_lod": (LOD,),
    "cand_hc_combo_v113_l1": (L1,),
    "cand_hc_combo_v113_l2": (L2,),
    "cand_hc_combo_v113_l3": (L3,),
    "cand_hc_combo_v113_rel1": (FA, L1, L2, L3),
    "cand_hc_combo_v113_rel1_lod": (FA, L1, L2, L3, LOD),
    "cand_hc_combo_v113_clean": (FA, LOD, L2),
    "cand_hc_combo_v113_clean_l1": (FA, LOD, L2, L1),
}
FLAGS = (FA, LOD, L1, L2, L3)


class OracleDiagHard3Arms(unittest.TestCase):
    def setUp(self):
        self.arms = {e["arm"]: e for e in json.loads(ARMS_JSON.read_text(encoding="utf-8"))}

    def test_children_are_parent_plus_their_flags(self):
        parent = self.arms["cand_hc_combo_v113"]
        for name, flags in CHILDREN.items():
            with self.subTest(arm=name):
                child = self.arms[name]
                for flag in flags:
                    self.assertNotIn(flag, parent["overrides"])
                    self.assertIs(child["overrides"][flag], True)
                self.assertEqual({k: v for k, v in child["overrides"].items() if k not in flags}, parent["overrides"])
                self.assertEqual(set(child), set(parent))
                for k in parent:
                    if k not in ("arm", "overrides"):
                        self.assertEqual(child[k], parent[k], k)
                self.assertNotIn("nflb_turn_cost_s_per_rad", child["overrides"])   # code default K only

    def test_clean_candidate_has_no_l1_or_l3(self):
        ov = self.arms["cand_hc_combo_v113_clean"]["overrides"]
        self.assertNotIn(L1, ov)
        self.assertNotIn(L3, ov)

    def test_clean_l1_is_clean_plus_l1_only(self):
        clean, cl1 = self.arms["cand_hc_combo_v113_clean"], self.arms["cand_hc_combo_v113_clean_l1"]
        self.assertEqual({k: v for k, v in cl1["overrides"].items() if k != L1}, clean["overrides"])
        self.assertIs(cl1["overrides"][L1], True)
        self.assertNotIn(L3, cl1["overrides"])
        self.assertEqual((cl1["max_w"], cl1["scan_w"]), (0.73, 0.53))               # speeds unchanged
        self.assertEqual({k: v for k, v in cl1.items() if k not in ("arm", "overrides")},
                         {k: v for k, v in clean.items() if k not in ("arm", "overrides")})

    def test_flags_default_off_in_code(self):
        src = (DEMO_DIR / "demo_autopilot.py").read_text(encoding="utf-8")
        self.assertIn(f'declare_parameter("{FA}", False)', src)
        for flag in (LOD, L1, L2, L3):
            self.assertIn(f"declare_parameter('{flag}', False)", src)
        for name in ("cand_hc_combo", "cand_hc_combo_v113"):
            for flag in FLAGS:
                self.assertNotIn(flag, self.arms[name]["overrides"], (name, flag))


if __name__ == "__main__":
    unittest.main()
