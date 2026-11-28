import json
import tempfile
import unittest
from pathlib import Path

from artifact_contract import rows_digest, model_digest, pin_revision, rewind_log,bind_cache,validate_cache

ROOT=Path(__file__).resolve().parent


class ArtifactContracts(unittest.TestCase):
    def test_changed_teacher_cache_or_labels_are_rejected(self):
        with tempfile.TemporaryDirectory(dir=ROOT) as tmp:
            p=Path(tmp);model=p/'model';model.mkdir();(model/'config.json').write_text('{}')
            cache=p/'teacher_fit.npz';cache.write_bytes(b'cached logits versionA')
            rows=[dict(id='unchangedID',label=1,premise='A runs',hypothesis='A moves')]
            meta=dict(model=str(model),retained_layers=[0],canonical_order=[0,1,2],max_length=128)
            bind_cache(cache,meta,rows);validate_cache(cache,meta,rows)
            with self.assertRaises(ValueError):validate_cache(cache,meta,[dict(rows[0],label=0)])
            cache.write_bytes(b'cached logits versionB')
            with self.assertRaises(ValueError):validate_cache(cache,meta,rows)

    def test_same_ids_do_not_hide_text_or_label_changes(self):
        a=[dict(id='same',premise='A runs',hypothesis='A moves',label=1)]
        b=[dict(a[0],label=0)];c=[dict(a[0],premise='A rests')]
        self.assertNotEqual(rows_digest(a),rows_digest(b));self.assertNotEqual(rows_digest(a),rows_digest(c))

    def test_model_content_and_tokenizer_are_bound(self):
        with tempfile.TemporaryDirectory(dir=ROOT) as tmp:
            p=Path(tmp);(p/'config.json').write_text('{}');(p/'model.safetensors').write_bytes(b'weights')
            first=model_digest(p);(p/'model.safetensors').write_bytes(b'changed')
            self.assertNotEqual(first,model_digest(p));first=model_digest(p)
            (p/'tokenizer.json').write_text('{}');self.assertNotEqual(first,model_digest(p))

    def test_interrupted_download_keeps_original_revision(self):
        with tempfile.TemporaryDirectory(dir=ROOT) as tmp:
            p=Path(tmp)
            self.assertEqual(pin_revision(p,'repo','commitA'),'commitA')
            self.assertEqual(pin_revision(p,'repo','commitB'),'commitA')
            with self.assertRaises(ValueError):pin_revision(p,'different_repo','commitA')

    def test_replayed_steps_preserved_in_separate_history(self):
        with tempfile.TemporaryDirectory(dir=ROOT) as tmp:
            f=Path(tmp)/'training.jsonl'
            f.write_text(''.join(json.dumps(dict(step=i,elapsed_seconds=i*2,tokens=10))+'\n' for i in range(1,6)))
            rewind_log(f,3)
            self.assertEqual([json.loads(line)['step'] for line in f.read_text().splitlines()],[1,2,3])
            histories=list(Path(tmp).glob('abandoned_attempt_*.jsonl'))
            self.assertEqual(len(histories),1)
            self.assertEqual([json.loads(line)['step'] for line in histories[0].read_text().splitlines()],[4,5])


if __name__=='__main__':unittest.main()
