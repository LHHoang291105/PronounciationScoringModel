"""GitHub-backed, Train-only runtime for the reviewed Word/Class model.

CPU is for forward/backward checks only. Optimizer steps require explicit
Google Colab CUDA execution. Model-only checkpoints cannot resume training.
"""
from dataclasses import replace
from datetime import datetime, timezone
import csv
import io
import json
import math
import os
from pathlib import Path
import random
import subprocess
import time
import uuid
import numpy as np
import torch
from torch.utils.data import DataLoader, Subset
from old_gop_baseline.artifacts import sha256, canonical, atomic_json, verify_data, claim, publish
from hierdrn.data.dataset import SpeechOceanNPZDataset
from hierdrn.data.reference_inputs import ReferenceStressDataset
from hierdrn.data.phone_quality import PhoneQualityDataset, collate_quality
from hierdrn.data.normalization import FeatureStatistics, TrainOnlyFeatureNormalizer
from hierdrn.training.protocol import load_frozen_split
from hierdrn.models.reviewed_model import make_reviewed_model
from hierdrn.experiments.reviewed_config import ReviewedConfig
from .word_class_loss import WordClassLoss,criterion


def move(value, device):
    if isinstance(value, torch.Tensor):
        return value.to(device)
    if isinstance(value, dict):
        return {k: move(v, device) for k, v in value.items()}
    if isinstance(value, tuple):
        return tuple(move(v, device) for v in value)
    if isinstance(value, list):
        return [move(v, device) for v in value]
    return value


def configure_environment():
    os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    return dict(python=os.sys.version.split()[0], torch=str(torch.__version__),
        numpy=str(np.__version__), cuda=torch.version.cuda,
        cudnn=torch.backends.cudnn.version(), deterministic=True, tf32=False)


def source_identity(repo, expected, strict=False):
    repo = Path(repo).resolve()
    if Path(__file__).resolve() != repo/'src/hierdrn/training/reviewed_runtime.py':
        raise ValueError('Executing source is not the selected Git checkout')
    hashes = {p: sha256(repo/p) for p in expected['source_files']}
    # This exact user-selected checkout is shared with the Windows sandbox
    # account. Trust only this path for these read commands, never globally.
    git = ['git', '-c', 'safe.directory='+repo.as_posix(), '-C', str(repo)]
    result = subprocess.run([*git, 'rev-parse', 'HEAD'],
        capture_output=True, text=True, check=True)
    dirty = subprocess.run([*git, 'status', '--porcelain', '--untracked-files=all', '--',
        *expected['source_files'], 'configs/reviewed/data_bundle.json', 'notebooks/HierDRN_WordClass.ipynb'],
        capture_output=True, text=True, check=True).stdout.strip()
    if strict and dirty:
        raise RuntimeError('Reviewed source/config/notebook is not committed cleanly')
    return dict(git_commit=result.stdout.strip(), source_hashes=hashes, dirty=bool(dirty))


class ReviewedBundle:
    def __init__(self, repo, data, config):
        if type(config) is not ReviewedConfig:
            raise ValueError('Expected ReviewedConfig')
        self.repo, self.root, self.config = Path(repo).resolve(), Path(data).resolve(), config
        self.expected = json.loads((self.repo/'configs/reviewed/data_bundle.json').read_text())
        self.hashes = verify_data(self.root, self.expected)
        self.source = source_identity(self.repo, self.expected)
        self.split = load_frozen_split(self.root/'splits')
        stats = FeatureStatistics.from_json((self.root/'statistics.json').read_text())
        original = self.expected['original_gop_path']
        data_path = self.root/'data/train.npz'
        if (stats.source != 'gopt_original' or stats.variant != 'V0_GOP84' or
            stats.source_sha256 != sha256(data_path) or stats.source_path != original or
            stats.fit_utterance_ids != tuple(sorted(self.split['train'])) or
            stats.validation_utterance_ids != tuple(sorted(self.split['validation']))):
            raise ValueError('Frozen normalizer source/split differs')
        stats = replace(stats, source_path=str(data_path))
        self.normalizer = TrainOnlyFeatureNormalizer(stats)
        sidecars = self.root/'sidecars'
        aliases = {str(data_path.resolve()): original}
        base = SpeechOceanNPZDataset(data_path.parent, 'train', expected_dimension=84,
            stress_mode=config.stress_mode,
            stress_sidecar_root=sidecars if config.stress_mode != 'none' else None,
            source_path_aliases=aliases if config.stress_mode != 'none' else None)
        if stats.feature_columns != tuple(base.feature_columns):
            raise ValueError('Feature schema differs')
        if set(base.utt_ids) != set(self.split['train']) | set(self.split['validation']):
            raise ValueError('Original Train population differs')
        if config.use_reference_stress:
            base = ReferenceStressDataset(base, sidecars, source_path_aliases=aliases)
        self.vocabulary = json.loads((self.root/'vocabulary.json').read_text())
        if len(self.vocabulary) != 43:
            raise ValueError('Expected frozen 43-row vocabulary')
        self.dataset = PhoneQualityDataset(base, self.root/'quality_targets.json', self.vocabulary)

    def contract(self):
        return dict(schema='hierdrn_word_class_v1', config=self.config.to_dict(), source=self.source,
            data_hashes=self.hashes, vocabulary=self.vocabulary, head_names=['accuracy', 'stress', 'total'],
            word_aggregation='mean_of_phone_predictions_v1', normalization='development_train_only_zscore_float64',
            loss='word_mse_plus_five_rater_soft_cross_entropy', phone_regression=False, pur=False,
            prediction_decoder=False, resume_supported=False, official_test=False,
            assumptions=dict(selective='concat_features_linear_3_sigmoid_scalar_source_weights',
                strategy_tokens='broadcast_over_phone_positions',
                word_context='shared_cnn_transformer_across_projected_streams',
                conv2d='one_map_time_feature_not_verified_author_layout',
                class_targets='English_phone_quality_not_Mandarin_unit_labels'))

    @property
    def fingerprint(self):
        return canonical(self.contract())

    def verify(self, strict=False):
        if verify_data(self.root, self.expected) != self.hashes:
            raise ValueError('Input changed')
        current = source_identity(self.repo, self.expected, strict)
        if current != self.source:
            raise ValueError('Source/commit changed; use a fresh runtime')

    def loader(self, partition, epoch=1, batch_size=25):
        if partition not in ('train', 'validation'):
            raise ValueError('Only Development Train/Validation are supported')
        if type(epoch) is not int or not 1 <= epoch <= 50:
            raise ValueError('Epoch: 1..50')
        ids = self.split[partition]
        if partition == 'train':
            order = np.random.default_rng(np.random.SeedSequence([self.config.seed, epoch])).permutation(len(ids))
            ids = tuple(ids[i] for i in order)
        rows = {u: i for i, u in enumerate(self.dataset.utt_ids)}
        return DataLoader(Subset(self.dataset, [rows[u] for u in ids]), batch_size=batch_size,
            shuffle=False, num_workers=0, collate_fn=collate_quality,
            generator=torch.Generator().manual_seed(self.config.seed))

    def prepare(self, batch, device='cpu'):
        return move(self.normalizer.transform_batch(batch), device)

    def model(self):
        return make_reviewed_model(self.config)[0]


def model_hash(model):
    import hashlib
    h = hashlib.sha256()
    for k, v in model.state_dict().items():
        h.update(k.encode()); h.update(v.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def save_checkpoint(path, model, bundle):
    torch.save(dict(contract=bundle.contract(), state_dict={k: v.detach().cpu().clone()
        for k, v in model.state_dict().items()}), path)


def load_checkpoint(path, model, bundle):
    payload = torch.load(path, map_location='cpu', weights_only=True)
    if type(payload) is not dict or set(payload) != {'contract', 'state_dict'} or canonical(payload['contract']) != canonical(bundle.contract()):
        raise ValueError('Checkpoint contract differs')
    state, expected = payload['state_dict'], model.state_dict()
    if type(state) is not dict or set(state) != set(expected) or any(
        not isinstance(v, torch.Tensor) or v.shape != expected[k].shape or
        v.dtype != expected[k].dtype or not torch.isfinite(v).all() for k, v in state.items()):
        raise ValueError('Checkpoint tensors differ')
    model.load_state_dict(state, strict=True)


def regression(pred, truth):
    p, t = np.asarray(pred, dtype=np.float64), np.asarray(truth, dtype=np.float64)
    if p.shape != t.shape or not p.size or not np.isfinite(p).all() or not np.isfinite(t).all():
        raise ValueError('Invalid metric arrays')
    defined = bool(p.size >= 2 and np.ptp(p) > 0 and np.ptp(t) > 0)
    mse = float(((p-t)**2).mean())
    return dict(n=int(p.size), pcc=float(np.corrcoef(p, t)[0, 1]) if defined else None,
        pcc_defined=defined, mae=float(np.abs(p-t).mean()), rmse=math.sqrt(mse),
        mse_0_to_10=mse, mse_0_to_2=mse/25)


@torch.no_grad()
def evaluate(model, bundle, max_batches=None, *, return_phone_records=False):
    was = model.training
    model.eval()
    records, seen, keys = [], set(), set()
    phone_records = []
    phone_predictions, phone_targets = [], []
    ce_sum, expected_agreement, class_count = 0., 0., 0
    try:
        for j, raw in enumerate(bundle.loader('validation')):
            if max_batches is not None and j >= max_batches:
                break
            if seen.intersection(raw['utt_ids']):
                raise ValueError('Repeated validation utterance')
            seen.update(raw['utt_ids'])
            batch = bundle.prepare(raw, next(model.parameters()).device)
            out = model.forward_batch(batch)
            loss = criterion(bundle)(out, batch)
            if return_phone_records:
                from .epoch_exports import phone_quality_records
                phone_records.extend(phone_quality_records(out, batch, bundle.vocabulary))
            pred = loss['word_predictions'].cpu()
            truth = raw['targets']['word_scores']
            valid = raw['targets']['word_target_valid']
            for i, (uid, wid) in enumerate(raw['alignment']['word_keys']):
                if not bool(valid[i]):
                    continue
                if (uid, wid) in keys:
                    raise ValueError('Duplicate validation word')
                keys.add((uid, wid)); row = dict(utt_id=uid, word_id=int(wid))
                for h, name in enumerate(('accuracy', 'stress', 'total')):
                    row[name+'_prediction'] = float(pred[i, h])*5
                    row[name+'_target'] = float(truth[i, h])*5
                records.append(row)
            count = loss['class_count']
            if count:
                ce_sum += float(loss['class_loss'])*count
                v = batch['targets']['phone_quality_valid']
                q = batch['targets']['phone_quality_distribution'][v]
                probabilities = out['phone_quality_logits'][v].detach().cpu().double().log_softmax(-1).exp()
                expert = q.detach().cpu().double()
                phone_predictions.extend((probabilities[:, 1]+2*probabilities[:, 2]).tolist())
                phone_targets.extend((expert[:, 1]+2*expert[:, 2]).tolist())
                classes = out['phone_quality_logits'][v].argmax(-1)
                expected_agreement += float(q.gather(-1, classes[:, None]).sum())
                class_count += count
    finally:
        model.train(was)
    if max_batches is None and (seen != set(bundle.split['validation']) or len(records) != 3187 or
        (bundle.config.use_class_head and class_count != 9459)):
        raise ValueError('Incomplete Validation')
    metrics = dict(word={name: regression([r[name+'_prediction'] for r in records],
        [r[name+'_target'] for r in records]) for name in ('accuracy', 'stress', 'total')},
        n_words=len(records), classification=dict(n_phones=class_count,
            cross_entropy=ce_sum/class_count if class_count else None,
            expert_agreement_at_argmax=expected_agreement/class_count if class_count else None),
        phone_regression=False, selection='validation_word_stress_pcc', official_test=False)
    from .phone_display import phone_score_metrics
    metrics['phone'] = phone_score_metrics(phone_predictions, phone_targets,
        class_head_enabled=bundle.config.use_class_head)
    if getattr(bundle,'phone_supervision',None)=='mse_class_expectation':
        word_mse=sum(v['mse_0_to_2'] for v in metrics['word'].values())/3
        metrics['training_objective']=dict(name='word_mse_plus_phone_expected_mse',
            word_weight=bundle.config.word_loss_weight,phone_mse_weight=bundle.config.class_loss_weight,
            ce_weight=0.,word_mse_0_to_2=word_mse,phone_mse_0_to_2=metrics['phone']['mse_0_to_2'],
            total=bundle.config.word_loss_weight*word_mse+bundle.config.class_loss_weight*metrics['phone']['mse_0_to_2'])
    json.dumps(metrics, allow_nan=False)
    if return_phone_records:
        identities={(r['utt_id'],r['phone_index']) for r in phone_records}
        if len(identities)!=len(phone_records):raise ValueError('Duplicate exported phone identity')
        if max_batches is None and len(phone_records)!=9459:raise ValueError('Incomplete phone export')
        return metrics, records, phone_records
    return metrics, records


def cpu_smoke(bundle):
    raw = next(iter(bundle.loader('train', batch_size=2)))
    batch = bundle.prepare(raw)
    model = bundle.model().eval(); before = model_hash(model)
    out = model.forward_batch(batch)
    result = criterion(bundle)(out, batch)
    result['loss'].backward()
    groups = ('input_encoder', 'phoneme_level', 'phoneme_unit_cga', 'word_level')
    if bundle.config.use_class_head:
        groups += ('class_linear',)
    for group in groups:
        grads = [p.grad for p in getattr(model, group).parameters() if p.grad is not None]
        if not grads or not all(torch.isfinite(g).all() for g in grads) or sum(float(g.abs().sum()) for g in grads) == 0:
            raise RuntimeError('Invalid gradient: ' + group)
    if model_hash(model) != before:
        raise RuntimeError('CPU smoke changed weights')
    memory = io.BytesIO(); save_checkpoint(memory, model, bundle); memory.seek(0)
    copy = bundle.model(); load_checkpoint(memory, copy, bundle)
    if model_hash(copy) != before:
        raise RuntimeError('Checkpoint roundtrip failed')
    probe, _ = evaluate(model, bundle, max_batches=1)
    report = dict(status='PASS', word_shape=list(out['score_seq'].shape),
        class_shape=list(out['phone_quality_logits'].shape) if bundle.config.use_class_head else None,
        word_loss=float(result['word_loss'].detach()), class_loss=float(result['class_loss'].detach()),
        total_loss=float(result['loss'].detach()), parameters=sum(p.numel() for p in model.parameters()),
        gradients_finite=True, weights_unchanged=True, checkpoint_roundtrip=True,
        validation_metrics_json=True, optimizer_updates=0)
    json.dumps(report, allow_nan=False)
    return report


def require_colab_cuda():
    if os.name == 'nt' or 'COLAB_RELEASE_TAG' not in os.environ or not torch.cuda.is_available():
        raise RuntimeError('Optimizer updates require explicit Colab GPU execution; CPU/Windows are audit only')


def fresh_gpu(bundle):
    require_colab_cuda()
    configure_environment()
    random.seed(bundle.config.seed); np.random.seed(bundle.config.seed); torch.manual_seed(bundle.config.seed)
    torch.cuda.manual_seed_all(bundle.config.seed)
    return bundle.model().cuda()


def make_optimizer(model,bundle):
    if hasattr(bundle,'optimizer_spec'):
        from .weight_decay_optimizer import make_adamw
        return make_adamw(model,bundle.optimizer_spec)
    return torch.optim.Adam(model.parameters(),lr=.001,weight_decay=0.)


def step(model, optimizer, bundle, raw):
    require_colab_cuda()
    if next(model.parameters()).device.type != 'cuda':
        raise RuntimeError('No CPU optimizer updates')
    model.train(); optimizer.zero_grad(set_to_none=True)
    batch = bundle.prepare(raw, 'cuda')
    result = criterion(bundle)(model.forward_batch(batch), batch)
    result['loss'].backward()
    grads = [p.grad for p in model.parameters() if p.grad is not None]
    if not grads or not all(torch.isfinite(g).all() for g in grads):
        raise RuntimeError('Nonfinite gradient')
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
    optimizer.step()
    if 'phone_mse_loss' in result:
        return dict(loss=float(result['loss'].detach()),word_loss=float(result['word_loss'].detach()),
            phone_mse_loss=float(result['phone_mse_loss'].detach()),class_ce_diagnostic=float(result['class_loss'].detach()))
    return {k: float(result[k].detach()) for k in ('loss','word_loss','class_loss')}


def gpu_smoke(bundle, user_requested=False):
    if user_requested is not True:
        raise RuntimeError('Explicit GPU smoke request required')
    bundle.verify(strict=True)
    model = fresh_gpu(bundle)
    before = model_hash(model)
    optimizer = make_optimizer(model,bundle)
    result = step(model, optimizer, bundle, next(iter(bundle.loader('train'))))
    if before == model_hash(model):
        raise RuntimeError('Disposable update had no effect')
    receipt = dict(fingerprint=bundle.fingerprint, status='PASS', optimizer_updates=1, losses=result)
    del model, optimizer
    torch.cuda.empty_cache()
    return receipt


def write_predictions(path, records):
    with Path(path).open('w', encoding='utf8', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(records[0]))
        writer.writeheader(); writer.writerows(records)


def train(bundle, output_root, receipt, *, user_requested=False, save_to_drive=True, export_zip=True,
          export_all_epochs=False):
    if type(export_all_epochs) is not bool:raise ValueError('export_all_epochs must be boolean')
    if user_requested is not True or type(receipt) is not dict or receipt.get('status') != 'PASS' or receipt.get('fingerprint') != bundle.fingerprint:
        raise RuntimeError('Explicit training and matching disposable GPU smoke PASS required')
    bundle.verify(strict=True)
    require_colab_cuda()
    output_root = Path(output_root)
    if not output_root.is_absolute():
        raise ValueError('Absolute output root required')
    if save_to_drive and (not Path('/content/drive').is_mount() or not output_root.resolve().is_relative_to(Path('/content/drive/MyDrive'))):
        raise RuntimeError('Drive output requires mounted MyDrive path')
    selection = output_root/bundle.config.run_name/f'seed{bundle.config.seed}'
    claim(selection/'selection.json', dict(fingerprint=bundle.fingerprint))
    attempt = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')+'_'+uuid.uuid4().hex[:8]
    local = Path('/content/hierdrn_word_class_attempts')/attempt
    local.mkdir(parents=True, exist_ok=False)
    destination = selection/'attempts'/attempt
    model = fresh_gpu(bundle)
    optimizer = torch.optim.Adam(model.parameters(), lr=.001, weight_decay=0.)
    torch.cuda.reset_peak_memory_stats()
    state = dict(status='INCOMPLETE', completed_epochs=0, planned_epochs=bundle.config.epochs,
        best_epoch=None, best_pcc=None, attempt=attempt, local_path=str(local), output=str(destination),
        optimizer_steps=0, gpu=torch.cuda.get_device_name(), environment=configure_environment(),
        resume_supported=False, training_seconds=0.)
    if export_all_epochs:state['epoch_export_policy']='all_epochs_word_phone_metrics_model_v1'
    atomic_json(local/'contract.json', bundle.contract())
    history = []; started = time.perf_counter()
    def persist():
        state['training_seconds'] = time.perf_counter()-started
        state['peak_gpu_allocated_bytes'] = torch.cuda.max_memory_allocated()
        atomic_json(local/'run_manifest.json', state)
        atomic_json(local/'history.json', history)
    persist()
    try:
        for epoch in range(1, bundle.config.epochs+1):
            losses = []
            for raw in bundle.loader('train', epoch=epoch):
                losses.append(step(model, optimizer, bundle, raw)); state['optimizer_steps'] += 1
            if export_all_epochs:
                metrics, records, phones = evaluate(model, bundle, return_phone_records=True)
            else:
                metrics, records = evaluate(model, bundle)
            pcc = metrics['word']['stress']['pcc']
            history.append(dict(epoch=epoch, training_batch_mean={k: sum(r[k] for r in losses)/len(losses)
                for k in losses[0]}, validation=metrics))
            if pcc is not None and (state['best_pcc'] is None or pcc > state['best_pcc']+1e-12):
                save_checkpoint(local/'best_model.pt', model, bundle)
                atomic_json(local/'final_metrics.json', metrics)
                write_predictions(local/'validation_predictions.csv', records)
                if export_all_epochs:write_predictions(local/'validation_phone_predictions.csv', phones)
                state.update(best_epoch=epoch, best_pcc=pcc)
            if export_all_epochs:
                from .epoch_exports import export_epoch
                export_epoch(local, destination, epoch, model, bundle, metrics, records, phones)
            state['completed_epochs'] = epoch
            persist()
            if export_all_epochs:
                # Exact epoch weights are already durable in epochs/epoch_NNN.zip.
                # Avoid copying best-so-far weights into 50 redundant snapshots.
                atomic_json(destination/'progress.json',state)
                atomic_json(destination/'history.json',history)
            else:
                publish(local, destination, f'epoch_{epoch:03d}', zip_prefix=bundle.config.run_name)
            print(f'Epoch {epoch}/{bundle.config.epochs}: Validation Stress PCC={pcc}'
                f' | Phone PCC={metrics.get("phone", {}).get("pcc")} MSE0-2={metrics.get("phone", {}).get("mse_0_to_2")}', flush=True)
            if getattr(bundle,'phone_supervision',None)=='mse_class_expectation' or getattr(bundle,'log_full_metrics',False):
                objective=metrics.get('training_objective',{}).get('total')
                if objective is None:
                    objective=bundle.config.word_loss_weight*sum(v['mse_0_to_2'] for v in metrics['word'].values())/3+bundle.config.class_loss_weight*metrics['classification']['cross_entropy']
                print('Word metrics:',json.dumps(metrics['word']),
                    '| Class CE:',metrics['classification']['cross_entropy'],
                    '| Validation objective:',objective,
                    '| Train batch means:',history[-1]['training_batch_mean'],flush=True)
        state['status'] = ('COMPLETE' if bundle.config.epochs == 50 else 'PILOT_COMPLETE') if state['best_epoch'] is not None else 'INVALID_NO_ELIGIBLE_CHECKPOINT'
        persist()
        result = publish(local, destination, 'final', export_zip=export_zip and not export_all_epochs, zip_prefix=bundle.config.run_name)
        if export_all_epochs:
            result['epoch_outputs_path']=str(destination/'epochs')
            if export_zip:
                from .epoch_exports import package_all_epochs
                result['zip_path']=package_all_epochs(local,destination,bundle.config.run_name)
        return dict(**result, **state)
    except BaseException as error:
        state.update(status='INCOMPLETE', exception_type=type(error).__name__)
        persist()
        try:
            publish(local, destination, 'interrupted_'+uuid.uuid4().hex[:8], zip_prefix=bundle.config.run_name)
        except Exception:
            pass
        raise
    finally:
        del model, optimizer
        torch.cuda.empty_cache()
