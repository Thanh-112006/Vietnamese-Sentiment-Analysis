import json

import numpy as np
import pytest

pytest.importorskip("torch")

from sentiment.absa.data import ASPECTS, Batch
from sentiment.absa.models.neural import NeuralAspectClassifier
from sentiment.absa.predict import decode
from sentiment.utils.config import load_config


@pytest.mark.parametrize("name", ["bilstm", "phobert"])
def test_neural_absa_roundtrip(tmp_path, name):
    cfg = load_config(f"configs/absa/{name}.yaml")
    cfg.update(device="cpu", epochs=2, batch_size=3, eval_batch_size=2, max_len=12,
               embedding_dim=4, hidden_size=8, fasttext_path=None)
    if name == "phobert":
        api = pytest.importorskip("transformers")
        from tokenizers import Tokenizer, models, pre_tokenizers

        source = tmp_path / "tiny"
        vocab = {"<pad>": 0, "<unk>": 1, "pin": 2, "camera": 3}
        raw = Tokenizer(models.WordLevel(vocab, unk_token="<unk>"))
        raw.pre_tokenizer = pre_tokenizers.Whitespace()
        tok = api.PreTrainedTokenizerFast(tokenizer_object=raw, pad_token="<pad>", unk_token="<unk>")
        tok.save_pretrained(source)
        api.RobertaModel(api.RobertaConfig(
            vocab_size=4, hidden_size=16, intermediate_size=32, num_hidden_layers=1,
            num_attention_heads=2, pad_token_id=0,
        ), add_pooling_layer=False).save_pretrained(source)
        cfg["pretrained"] = str(source)
    y = np.arange(40).reshape(4, 10) % 4
    batch = Batch(["a", "b", "c", "d"], ["pin tốt", "camera", "pin yếu", "camera đẹp pin tốt"],
                  y, np.zeros(4, dtype=bool))
    model = NeuralAspectClassifier(cfg)
    model.fit(batch, batch)
    assert model.best_epoch == max(model.history, key=lambda h: h["dev_pair_f1"])["epoch"]
    p = model.predict_proba(batch.texts)
    assert p.shape == (4, len(ASPECTS), 4)
    assert len(decode(p)) == 4
    np.testing.assert_allclose(p.sum(-1), 1, atol=1e-6)
    folder = tmp_path / "checkpoint"
    model.save(folder)
    restored = NeuralAspectClassifier.load(folder, device="cpu")
    np.testing.assert_allclose(restored.predict_proba(batch.texts[::-1])[::-1], p, atol=1e-5)
    path = folder / "metadata.json"
    meta = json.loads(path.read_text(encoding="utf-8"))
    meta["states"].reverse()
    path.write_text(json.dumps(meta), encoding="utf-8")
    with pytest.raises(ValueError, match="Thứ tự"):
        NeuralAspectClassifier.load(folder)
