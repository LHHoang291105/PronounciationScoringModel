"""Local audio/word/phone inspector. Standard library only; no model inference."""
from __future__ import annotations

import argparse
import array
import csv
import hashlib
import io
import json
import math
import re
import sys
import wave
import zipfile
from collections import Counter, defaultdict
from functools import lru_cache
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

TASKS = ('accuracy', 'stress', 'total')
VOWELS = frozenset('AA AE AH AO AW AY EH ER EY IH IY OW OY UH UW'.split())
CONSONANTS = frozenset('B CH D DH F G HH JH K L M N NG P R S SH T TH V W Y Z ZH'.split())
DEFAULT_DATA = Path('D:/AI/datasets/speechocean762_original/extracted/speechocean762')
DEFAULT_BUNDLE = Path('D:/AI/HierDRN_experiments/GOP_LSTM_seed42_ErrorAudit/run_bundle.zip')
DEFAULT_ALIGNMENT = Path('D:/AI/HierDRN_experiments/Original_Gop_Variants/source_alignments')
STATIC = Path(__file__).with_name('static')


def uid_text(value):
    text = str(value).strip()
    if not re.fullmatch(r'\d{1,9}', text):
        raise ValueError('Invalid utterance ID')
    return text.zfill(9)


def phone_info(token):
    match = re.fullmatch(r'([A-Z]+)([012]?)', token)
    base, mark = match.groups() if match else (token, '')
    kind = 'vowel' if base in VOWELS else 'consonant' if base in CONSONANTS else 'unknown'
    stress = int(mark) if kind == 'vowel' and mark else None
    # ID1 includes N/A and unresolved vowels; mask distinguishes explicit stress.
    return dict(reference=token, base=base, kind=kind, reference_class=stress,
                reference_stress_id=stress+2 if stress is not None else 1,
                reference_stress_mask=stress is not None,
                stress_status=('unstressed', 'primary', 'secondary')[stress] if stress is not None
                else 'not_applicable' if kind == 'consonant' else 'missing_or_unknown')


def expert_phone_info(detail, reference):
    """Decode documented annotation symbols, never infer the actual wrong phone."""
    raters = detail.get('phones', [])
    if len(raters) != 5 or detail.get('ref-phones', '').split() != reference:
        return dict(valid=False, reason='Expert/reference phone mismatch', per_phone=[], insertions=[])
    vectors, insertions = [], []
    for expert, annotation in enumerate(raters):
        tokens, values = [], []
        for token in annotation.split():
            m = re.fullmatch(r'(?:([A-Z]+[012]?)|\{([A-Z]+[012]?)\}|\(([A-Z]+[012]?)\)|\[([A-Z]+[012]?)\])', token)
            if not m:
                return dict(valid=False, reason='Unknown expert annotation', per_phone=[], insertions=[])
            normal, accented, incorrect, inserted = m.groups()
            if inserted:
                insertions.append(dict(expert=expert+1, after_reference_index=len(tokens)-1, phone=inserted))
            else:
                tokens.append(normal or accented or incorrect)
                values.append(2 if normal else 1 if accented else 0)
        if tokens != reference:
            return dict(valid=False, reason='Expert phone order mismatch', per_phone=[], insertions=insertions)
        vectors.append(values)
    return dict(valid=True, reason=None, insertions=insertions,
                per_phone=[dict(expert_quality=[v[i] for v in vectors],
                                expert_mean=sum(v[i] for v in vectors)/5,
                                class_target=[sum(v[i] == c for v in vectors)/5 for c in range(3)])
                           for i in range(len(reference))])


def key_values(path):
    if not path.exists():
        return {}
    return dict(line.split(maxsplit=1) for line in path.read_text(encoding='utf8').splitlines() if line.strip())


class InspectionStore:
    def __init__(self, dataset_root=DEFAULT_DATA, *, bundle=None, predictions=None,
                 alignments=DEFAULT_ALIGNMENT, include_all=False):
        self.root = Path(dataset_root).resolve()
        self.scores = json.loads((self.root/'resource/scores.json').read_text(encoding='utf8'))
        self.detail = json.loads((self.root/'resource/scores-detail.json').read_text(encoding='utf8'))
        self.predictions = {}
        self.context = dict(checkpoint_epoch=None, completed_epochs=None, source='No predictions', history=[], prediction_scope='Unknown')
        if bundle and predictions:
            raise ValueError('Choose bundle OR predictions CSV')
        if bundle:
            with zipfile.ZipFile(bundle) as z:
                def member(name):
                    entries=[n for n in z.namelist() if Path(n).name == name]
                    if len(entries) != 1 or z.getinfo(entries[0]).file_size > 40_000_000:
                        raise ValueError('Ambiguous/oversized/missing artifact '+name)
                    return z.read(entries[0])
                manifest=json.loads(member('snapshot_manifest.json'))
                for name in ('validation_predictions.csv', 'run_manifest.json', 'history.json', 'contract.json'):
                    if hashlib.sha256(member(name)).hexdigest() != manifest['files'][name]:
                        raise ValueError('Artifact hash mismatch: '+name)
                run=json.loads(member('run_manifest.json'))
                contract=json.loads(member('contract.json'))
                self.context.update(checkpoint_epoch=run['best_epoch'],completed_epochs=run['completed_epochs'],
                                    source=str(Path(bundle).name), config=contract.get('config', {}),
                                    history=json.loads(member('history.json')),
                                    source_commit=contract.get('source', {}).get('git_commit'),prediction_scope='Validation')
                self._read_predictions(member('validation_predictions.csv').decode('utf-8-sig'))
        elif predictions:
            self.context['source']=Path(predictions).name
            self._read_predictions(Path(predictions).read_text(encoding='utf-8-sig'))
        self.wavs, self.speakers, self.partitions = {}, {}, {}
        for split in ('train', 'test'):
            folder=self.root/split
            speakers=key_values(folder/'utt2spk')
            ages, genders=key_values(folder/'spk2age'), key_values(folder/'spk2gender')
            for raw_id, relative in key_values(folder/'wav.scp').items():
                uid=uid_text(raw_id)
                candidate=(self.root/relative).resolve()
                if not candidate.is_relative_to(self.root/'WAVE'):
                    raise ValueError('WAV outside dataset WAVE root')
                self.wavs[uid]=candidate
                spk=speakers.get(raw_id)
                self.speakers[uid]=dict(id=spk, age=ages.get(spk), gender=genders.get(spk))
                self.partitions[uid]=split
        self.ids=set(self.scores) if include_all or not self.predictions else {u for u,_ in self.predictions}
        self.alignments=defaultdict(list)
        if alignments and Path(alignments).exists():
            files=sorted(Path(alignments).glob('*phone_intervals.csv')) if Path(alignments).is_dir() else [Path(alignments)]
            for p in files:
                with p.open(encoding='utf-8-sig',newline='') as f:
                    for r in csv.DictReader(f):
                        uid=uid_text(r['utt'])
                        if uid in self.ids:
                            self.alignments[uid].append(dict(label=r['phone'],start=float(r['start_s']),end=float(r['end_s'])))
        self.catalog_rows=[]
        for uid in sorted(self.ids):
            for wid,w in enumerate(self.scores[uid]['words']):
                pred=self.predictions.get((uid,wid))
                self.catalog_rows.append(dict(utt_id=uid,word_id=wid,word=w['text'],sentence=self.scores[uid]['text'],
                                              speaker=self.speakers.get(uid,{}).get('id'), targets={h:w[h] for h in TASKS},
                                              predictions={h:pred[h+'_prediction'] if pred else None for h in TASKS}))

    def _read_predictions(self, text):
        for r in csv.DictReader(io.StringIO(text)):
            uid,wid=uid_text(r['utt_id']),int(r['word_id'])
            if wid < 0 or uid not in self.scores or wid >= len(self.scores[uid]['words']):
                raise ValueError('Unknown word key')
            if (uid,wid) in self.predictions:
                raise ValueError('Duplicate word prediction')
            parsed={}
            for h in TASKS:
                p,t=float(r[h+'_prediction']),float(r[h+'_target'])
                if not all(map(math.isfinite,(p,t))) or abs(t-self.scores[uid]['words'][wid][h])>1e-5:
                    raise ValueError('Nonfinite prediction or target mismatch')
                parsed.update({h+'_prediction':p,h+'_target':t})
            self.predictions[uid,wid]=parsed

    def wav_path(self, uid):
        uid=uid_text(uid)
        if uid not in self.ids or uid not in self.wavs or not self.wavs[uid].is_file():
            raise KeyError('Audio not available')
        return self.wavs[uid]

    @lru_cache(maxsize=64)
    def waveform(self, uid):
        with wave.open(str(self.wav_path(uid)), 'rb') as w:
            channels,width,rate,frames=w.getnchannels(),w.getsampwidth(),w.getframerate(),w.getnframes()
            if width != 2 or w.getcomptype() != 'NONE':
                raise ValueError('Waveform preview supports uncompressed PCM16; original WAV remains available')
            data=array.array('h',w.readframes(frames))
            if sys.byteorder != 'little': data.byteswap()
            # Channel0 preview for multichannel audio, without altering the original file.
            samples=data[::channels]
            step=max(1,math.ceil(len(samples)/1800))
            peaks=[[min(samples[i:i+step])/32768,max(samples[i:i+step])/32768] for i in range(0,len(samples),step)]
            return dict(sample_rate=rate,channels=channels,sample_width_bytes=width,n_frames=frames,
                        duration=frames/rate,peaks=peaks,display_channel=0)

    def timing(self, uid):
        reference=[p for w in self.scores[uid]['words'] for p in w['phones']]
        found=[r for r in self.alignments.get(uid,[]) if r['label'].split('_')[0] not in ('SIL','SPN','NSN')]
        base=lambda t:re.sub(r'[012]$','',t.split('_')[0])
        if len(found) != len(reference) or [base(r['label']) for r in found] != [base(p) for p in reference]:
            return dict(valid=False,reason='Missing alignment or phone count/order mismatch',phones=[],stress_label_differences=None)
        duration=self.waveform(uid)['duration']
        if any(not (math.isfinite(r['start']) and math.isfinite(r['end']) and 0<=r['start']<r['end']<=duration+.001)
               or (i and r['start']<found[i-1]['end']-.001) for i,r in enumerate(found)):
            return dict(valid=False,reason='Invalid, overlapping or out-of-audio alignment bounds',phones=[],stress_label_differences=None)
        return dict(valid=True,reason=None,phones=found,
                    stress_label_differences=sum(r['label'].split('_')[0]!=p for r,p in zip(found,reference)))

    @lru_cache(maxsize=64)
    def utterance(self, uid):
        uid=uid_text(uid)
        if uid not in self.ids: raise KeyError('Utterance outside loaded scope')
        source=self.scores[uid]; detail=self.detail.get(uid, {})
        audio=self.waveform(uid)
        timing=self.timing(uid)
        words=[]; offset=0
        for wid,w in enumerate(source['words']):
            dw=detail.get('words',[])[wid] if wid<len(detail.get('words',[])) else {}
            expert=expert_phone_info(dw,w['phones'])
            phones=[]
            for i,token in enumerate(w['phones']):
                ph=dict(index=i,utterance_phone_index=offset+i,**phone_info(token),
                        phone_accuracy_target=w['phones-accuracy'][i])
                if expert['valid']:ph.update(expert['per_phone'][i])
                ph['timing']=timing['phones'][offset+i] if timing['valid'] else None
                phones.append(ph)
            pred=self.predictions.get((uid,wid))
            targets={h:w[h] for h in TASKS}
            predictions={h:pred[h+'_prediction'] if pred else None for h in TASKS}
            words.append(dict(word_id=wid,text=w['text'],phones=phones,targets=targets,predictions=predictions,
                              errors={h:predictions[h]-targets[h] if pred else None for h in TASKS},
                              experts={h:dw.get(h) for h in TASKS}, expert_phone_info=expert,
                              expert_phone_annotations=dw.get('phones',[]),
                              timing=dict(start=phones[0]['timing']['start'],end=phones[-1]['timing']['end']) if timing['valid'] and phones else None))
            offset+=len(phones)
        return dict(utt_id=uid,text=source['text'],speaker=self.speakers.get(uid,{}),original_partition=self.partitions.get(uid),
                    prediction_scope=self.context['prediction_scope'] if any((uid,w['word_id']) in self.predictions for w in words) else 'No model predictions',
                    audio={k:v for k,v in audio.items() if k!='peaks'},words=words,
                    alignment={k:v for k,v in timing.items() if k!='phones'},
                    sentence_targets={k:v for k,v in source.items() if k not in ('text','words')},
                    sentence_experts={k:v for k,v in detail.items() if k not in ('text','words')},
                    checkpoint_epoch=self.context['checkpoint_epoch'])

    def catalog(self, query='', task='accuracy', target=None, offset=0,limit=200):
        if task not in TASKS:raise ValueError('Unknown task')
        q=query.casefold().strip();rows=[]
        for r in self.catalog_rows:
            if q and q not in (' '.join(str(r[k] or '') for k in ('utt_id','word','sentence','speaker'))).casefold():continue
            if target is not None and r['targets'][task]!=target:continue
            p=r['predictions'][task]
            rows.append(dict(r,error=p-r['targets'][task] if p is not None else None))
        rows.sort(key=lambda r:(r['error'] is None,-abs(r['error'] or 0),r['utt_id'],r['word_id']))
        return dict(total=len(rows),offset=offset,rows=rows[offset:offset+limit],
                    next_offset=offset+limit if offset+limit<len(rows) else None)

    def meta(self):
        return dict(**self.context,n_utterances=len(self.ids),n_words=len(self.catalog_rows),n_predicted_words=len(self.predictions),
                    reference_stress_is_learner_stress=False,
                    alignment_source='Existing local Kaldi forced alignment; reference-constrained, not a recognition result',
                    annotation_legend={'plain':'quality2: correct','{}':'quality1: accented','()':'quality0: wrong/missing','[]':'expert-annotated insertion; no reference position'},
                    scoring_note='Expert phone labels are not model predictions; wrong-phone identity is not decoded by HierDRN.')


def make_handler(store, *, static_routes=None):
    routes=static_routes or {'/':('index.html','text/html'),'/viewer.js':('viewer.js','text/javascript'),'/viewer.css':('viewer.css','text/css')}
    class Handler(BaseHTTPRequestHandler):
        def log_message(self,fmt,*args):pass
        def send_bytes(self,status,payload,mime,extra=None):
            self.send_response(status)
            self.send_header('Content-Type',mime)
            self.send_header('Content-Length',str(len(payload)))
            self.send_header('Cache-Control','no-store')
            self.send_header('X-Content-Type-Options','nosniff')
            self.send_header('Content-Security-Policy',"default-src 'self'; script-src 'self'; style-src 'self'; media-src 'self'; connect-src 'self'; frame-ancestors 'none'")
            for k,v in (extra or {}).items():self.send_header(k,v)
            self.end_headers()
            if self.command!='HEAD':self.wfile.write(payload)
        def json(self,value,status=200):
            self.send_bytes(status,json.dumps(value,ensure_ascii=False,allow_nan=False).encode(), 'application/json; charset=utf-8')
        def do_HEAD(self):self.do_GET()
        def do_GET(self):
            if self.headers.get('Host','').split(':')[0] not in ('127.0.0.1','localhost'):
                return self.json({'error':'Local host only'},403)
            try:
                url=urlsplit(self.path);q=parse_qs(url.query)
                get=lambda k,default='':q.get(k,[default])[0]
                if url.path=='/favicon.ico':return self.send_bytes(204,b'','image/x-icon')
                if url.path in routes:
                    name,mime=routes[url.path]
                    return self.send_bytes(200,(STATIC/name).read_bytes(),mime+'; charset=utf-8')
                if url.path=='/api/meta':return self.json(store.meta())
                if url.path=='/api/catalog':
                    target=float(get('target')) if get('target') else None
                    offset=max(0,int(get('offset','0'))); limit=min(1000,max(1,int(get('limit','200'))))
                    return self.json(store.catalog(get('query'),get('task','accuracy'),target,offset,limit))
                if url.path=='/api/utterance':return self.json(store.utterance(get('id')))
                if url.path=='/api/waveform':return self.json(store.waveform(uid_text(get('id'))))
                if url.path=='/api/audio':
                    p=store.wav_path(get('id')); size=p.stat().st_size; start,end=0,size-1
                    range_header=self.headers.get('Range');status=200
                    if range_header:
                        m=re.fullmatch(r'bytes=(\d*)-(\d*)',range_header)
                        if not m or not any(m.groups()):return self.send_bytes(416,b'','audio/wav',{'Content-Range':f'bytes */{size}'})
                        a,b=m.groups()
                        if a:start=int(a);end=min(int(b),size-1) if b else size-1
                        else:start=max(0,size-int(b))
                        if start>=size or start>end:return self.send_bytes(416,b'','audio/wav',{'Content-Range':f'bytes */{size}'})
                        status=206
                    with p.open('rb') as f:f.seek(start);payload=f.read(end-start+1)
                    extra={'Accept-Ranges':'bytes'}
                    if status==206:extra['Content-Range']=f'bytes {start}-{end}/{size}'
                    return self.send_bytes(status,payload,'audio/wav',extra)
                return self.json({'error':'Not found'},404)
            except KeyError as e:return self.json({'error':str(e)},404)
            except (ValueError,IndexError) as e:return self.json({'error':str(e)},400)
            except (OSError,wave.Error) as e:return self.json({'error':str(e)},422)
    return Handler


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset-root',type=Path,default=DEFAULT_DATA)
    group=parser.add_mutually_exclusive_group()
    group.add_argument('--bundle',type=Path)
    group.add_argument('--predictions',type=Path)
    parser.add_argument('--alignments',type=Path,default=DEFAULT_ALIGNMENT)
    parser.add_argument('--all-utterances',action='store_true',help='Include unlabeled-by-model Train/Test records for inspection only')
    parser.add_argument('--port',type=int,default=8765)
    parser.add_argument('--open-browser',action='store_true')
    args=parser.parse_args()
    bundle=args.bundle or (DEFAULT_BUNDLE if not args.predictions else None)
    store=InspectionStore(args.dataset_root,bundle=bundle,predictions=args.predictions,alignments=args.alignments,include_all=args.all_utterances)
    server=ThreadingHTTPServer(('127.0.0.1',args.port),make_handler(store))
    print(f'Viewer: http://127.0.0.1:{server.server_port} | words={len(store.catalog_rows)} | checkpoint={store.context["checkpoint_epoch"]}',flush=True)
    if args.open_browser:
        import webbrowser
        webbrowser.open(f'http://127.0.0.1:{server.server_port}')
    try:server.serve_forever()
    except KeyboardInterrupt:pass
    finally:server.server_close()


if __name__=='__main__':main()
