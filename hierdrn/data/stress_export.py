"""Validated, transactional inference cache and non-destructive artifact writes."""
import hashlib
import io
import json
import os
from pathlib import Path
import sqlite3
import tempfile

import numpy as np


class IntegrityError(ValueError):
    pass


def validate_prediction(a):
    """Validate one phone-aligned utterance. Labels never define detector validity."""
    required = {"phone_id","word_id","mask","padding_mask","nucleus_mask","reference_ids",
                "detector_valid","mapping_valid","logits","probabilities","log_probabilities",
                "raw_stress_lpr","reference_class","word_token_ids","word_target_valid","word_scores_raw"}
    if not required <= set(a):
        raise IntegrityError("Missing prediction arrays")
    m = a["mask"];length = len(m)
    if m.ndim != 1 or m.dtype != np.bool_ or not m.any():
        raise IntegrityError("Expected nonempty phone-valid mask")
    for k in ("padding_mask","nucleus_mask","detector_valid","mapping_valid"):
        if a[k].shape != m.shape or a[k].dtype != np.bool_:
            raise IntegrityError("Invalid boolean mask: "+k)
    if not np.array_equal(a["padding_mask"],~m):
        raise IntegrityError("Padding/phone mask mismatch")
    if np.any(a["detector_valid"] & ~(a["nucleus_mask"] & a["mapping_valid"] & m)):
        raise IntegrityError("Invalid detector availability")
    if np.any(a["nucleus_mask"] & ~m) or not np.array_equal(a["reference_ids"]==0,~m):
        raise IntegrityError("Nucleus/reference padding mismatch")
    refs=np.where(a["reference_ids"]>=2,a["reference_ids"]-2,-1)
    if not np.array_equal(refs,a["reference_class"]):
        raise IntegrityError("Canonical reference class changed")
    valid=a["detector_valid"]
    for k in ("logits","probabilities","log_probabilities"):
        if a[k].shape!=(length,3) or not np.isfinite(a[k][valid]).all():
            raise IntegrityError("Invalid active prediction: "+k)
    p=a["probabilities"][valid]
    if np.any(p<0) or np.any(p>1) or not np.allclose(p.sum(-1),1,atol=1e-5):
        raise IntegrityError("Probabilities are not normalized")
    if valid.any():
        x=a["logits"][valid].astype(np.float64)
        e=np.exp(x-x.max(-1,keepdims=True));expected=e/e.sum(-1,keepdims=True)
        if not np.allclose(p,expected,atol=2e-6,rtol=2e-5):
            raise IntegrityError("Class probabilities/logits disagree")
        if not np.allclose(np.exp(a["log_probabilities"][valid]),p,atol=2e-6):
            raise IntegrityError("Log probabilities disagree")
    available=valid & (refs>=0)
    if a["raw_stress_lpr"].shape!=(length,2) or not np.isfinite(a["raw_stress_lpr"][available]).all():
        raise IntegrityError("Invalid LPR")
    if np.any(a["raw_stress_lpr"][~available]!=0):
        raise IntegrityError("Unavailable LPR must be neutral")
    for i in np.flatnonzero(available):
        r=int(refs[i]);c=[v for v in range(3) if v!=r]
        expected=a["log_probabilities"][i,r]-a["log_probabilities"][i,c]
        if not np.allclose(a["raw_stress_lpr"][i],expected,atol=2e-6,rtol=1e-5):
            raise IntegrityError("Pairwise LPR competitor order mismatch")
    words=a["word_token_ids"]
    if words.ndim!=1 or len(set(words.tolist()))!=len(words) or set(words.tolist())!=set(a["word_id"][m].tolist()):
        raise IntegrityError("Word targets were dropped or duplicated")
    if a["word_target_valid"].dtype!=np.bool_ or a["word_target_valid"].shape!=words.shape or not a["word_target_valid"].all():
        raise IntegrityError("All original word targets must be retained")
    if a["word_scores_raw"].shape!=(len(words),3) or not np.isfinite(a["word_scores_raw"]).all():
        raise IntegrityError("Invalid unique-word targets")


class ResumeStore:
    """One transaction per validated utterance; Train/Test identities stay separate."""
    def __init__(self,path,run_signature):
        self.db=sqlite3.connect(str(path))
        self.db.execute("PRAGMA journal_mode=WAL")
        self.db.executescript("CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY,value TEXT NOT NULL);"
            "CREATE TABLE IF NOT EXISTS predictions (split TEXT,utt TEXT,source TEXT,payload BLOB,digest TEXT,info TEXT,PRIMARY KEY(split,utt));"
            "CREATE TABLE IF NOT EXISTS failures (split TEXT,utt TEXT,error TEXT,PRIMARY KEY(split,utt));")
        previous=self.get_meta("signature")
        if previous is not None and previous!=run_signature:
            self.close();raise IntegrityError("Run configuration/source signature changed; use a new run")
        self.set_meta("signature",run_signature)

    def close(self):
        self.db.close()

    def get_meta(self,key):
        row=self.db.execute("SELECT value FROM meta WHERE key=?",(key,)).fetchone()
        return None if row is None else json.loads(row[0])

    def set_meta(self,key,value):
        with self.db:self.db.execute("INSERT OR REPLACE INTO meta VALUES (?,?)",(key,json.dumps(value,allow_nan=False)))

    def get(self,split,utt,source):
        row=self.db.execute("SELECT source,payload,digest,info FROM predictions WHERE split=? AND utt=?",(split,utt)).fetchone()
        if row is None:return None
        if row[0]!=source or hashlib.sha256(row[1]).hexdigest()!=row[2]:
            raise IntegrityError(f"Changed/corrupt cached prediction: {split}/{utt}")
        with np.load(io.BytesIO(row[1]),allow_pickle=False) as z:a={k:z[k] for k in z.files}
        validate_prediction(a)
        return a,json.loads(row[3])

    def put(self,split,utt,source,arrays,info):
        if self.get(split,utt,source) is not None:
            raise IntegrityError("Refusing to overwrite a valid completed utterance")
        validate_prediction(arrays)
        buffer=io.BytesIO();np.savez_compressed(buffer,**arrays);payload=buffer.getvalue()
        with self.db:
            self.db.execute("INSERT INTO predictions VALUES (?,?,?,?,?,?)",
                (split,utt,source,payload,hashlib.sha256(payload).hexdigest(),json.dumps(info,allow_nan=False)))
            self.db.execute("DELETE FROM failures WHERE split=? AND utt=?",(split,utt))

    def fail(self,split,utt,error):
        with self.db:self.db.execute("INSERT OR REPLACE INTO failures VALUES (?,?,?)",(split,utt,str(error)))


def write_json(path,value,*,progress=False):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    if path.exists() and not progress:
        if json.loads(path.read_text(encoding="utf8"))!=value:raise IntegrityError("Existing JSON differs: "+str(path))
        return
    with tempfile.NamedTemporaryFile(dir=path.parent,suffix=".tmp",mode="w",encoding="utf8",delete=False) as f:
        json.dump(value,f,indent=2,allow_nan=False);tmp=f.name
    os.replace(tmp,path)


def write_npz(path,arrays):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    if path.exists():
        with np.load(path,allow_pickle=False) as z:
            if set(z.files)!=set(arrays) or any(not np.array_equal(z[k],v) for k,v in arrays.items()):
                raise IntegrityError("Existing NPZ differs: "+str(path))
        return
    with tempfile.NamedTemporaryFile(dir=path.parent,suffix=".npz",delete=False) as f:tmp=f.name
    np.savez_compressed(tmp,**arrays);os.replace(tmp,path)
