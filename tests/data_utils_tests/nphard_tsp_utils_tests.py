import unittest

import pandas as pd

from eureka_ml_insights.data_utils.nphard_tsp_utils import (
    NPHARDTSPExtractAnswer,
)


class TestNPHARDTSPExtractAnswer(unittest.TestCase):
    def test_non_string_paths_do_not_interrupt_the_batch(self):
        df = pd.DataFrame(
            {
                "raw_output": [
                    '<final_answer>{"Path": [0, 1, 2, 0]}</final_answer>',
                    '<final_answer>{"Path": 123}</final_answer>',
                    '<final_answer>{"Path": "0->1->2->0"}</final_answer>',
                ]
            }
        )

        result = NPHARDTSPExtractAnswer("raw_output", "model_output").transform(df)

        self.assertEqual(result["model_output"].tolist(), ["0,0,0,0", "0,0,0,0", "0,1,2,0"])
