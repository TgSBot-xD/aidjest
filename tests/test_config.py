import unittest

from config import Config


class ConfigTests(unittest.TestCase):
    def test_default_parameter_count_matches_architecture(self):
        self.assertEqual(Config().n_params, 113_841_152)

    def test_parameter_count_is_recomputed_after_override(self):
        config = Config()
        original = config.n_params
        config.model.n_layers = 2
        self.assertNotEqual(config.n_params, original)

    def test_learned_positions_are_counted_without_rope(self):
        config = Config()
        with_rope = config.n_params
        config.model.rope = False
        self.assertEqual(
            config.n_params - with_rope,
            config.model.max_seq_len * config.model.d_model,
        )

    def test_scaled_parameter_count_matches_architecture(self):
        config = Config()
        config.model.d_model = 768
        config.model.n_heads = 12
        config.model.n_layers = 24
        self.assertEqual(config.n_params, 208_504_320)


if __name__ == "__main__":
    unittest.main()
