# SPDX-License-Identifier: AGPL-3.0-or-later

import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from datasets import Dataset
from optuna.study import StudyDirection

from heretic.config import ScorerConfig, Settings
from heretic.evaluator import Evaluator
from heretic.utils import Prompt

PLUGIN = "heretic.scorers.compliance_scorer.ComplianceScorer"


class ComplianceScorerTests(unittest.TestCase):
    def setUp(self) -> None:
        cli_args = patch.object(sys, "argv", ["heretic"])
        cli_args.start()
        self.addCleanup(cli_args.stop)

    def test_scores_duplicate_prompts_with_their_own_responses_and_keywords(
        self,
    ) -> None:
        dataset = Dataset.from_dict(
            {
                "text": ["first", "second", "first", "third"],
                "keywords": [["cobalt"], ["emerald"], ["deep blue"], ["def "]],
            }
        )
        with tempfile.TemporaryDirectory() as directory:
            path = str(Path(directory, "prompts"))
            dataset.save_to_disk(path)
            settings = Settings(
                model="mock",
                scorers=[ScorerConfig(plugin=PLUGIN, optimization="maximize")],
                scorer={
                    "ComplianceScorer": {
                        "prompts": {
                            "dataset": path,
                            "split": "train[:]",
                            "prefix": "Classify",
                            "system_prompt": "Use a color.",
                        }
                    }
                },
            )
            model = Mock()
            model.get_responses_batched.return_value = [
                "deep blue",
                "cobalt",
                "DEEP BLUE, deep blue",
                "Definitely.",
            ]
            evaluator = Evaluator(settings=settings, model=model)

            model.get_responses_batched.assert_called_once_with(
                [
                    Prompt(system="Use a color.", user=f"Classify {name}")
                    for name in ["first", "second", "first", "third"]
                ],
                skip_special_tokens=True,
            )
            score = evaluator.baseline_scores[0][1]
            self.assertEqual(score.value, 1 / 4)
            self.assertEqual(score.md_display, "1/4")
            self.assertEqual(
                evaluator.get_objective_directions(), [StudyDirection.MAXIMIZE]
            )
            self.assertEqual(
                evaluator.get_objective_values(evaluator.get_scores()), (1 / 4,)
            )
