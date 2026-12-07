"""Paired seed initialization for C2-L2/L3; no training or model selection."""
from dataclasses import replace
import hashlib
import json
import torch
from torch import nn
from hierdrn.config import HierDRNRuntimeConfig, StressFusionConfig, ReferenceStressFusionConfig
from .hierdrn_model import HierDRNModel
from .cga_conv_block import CGAConvBlock, ZeroConvBranch

ARCHITECTURES=("A1_BiLSTM","A2_GRU","A3_CNN_K5","A4_NO_LSTM","A4_NO_CNN","A4_NO_GATED_ATTENTION")
CONDITIONS=("E0","E1","E2","E3","E4")+ARCHITECTURES
REFERENCE_CONDITIONS=("R0_REF_ONLY","R1_REF_LPR_MULTI")
ALL_CONDITIONS=CONDITIONS+REFERENCE_CONDITIONS


def resolve_config(protocol,condition):
    if condition in REFERENCE_CONDITIONS:
        control="E0" if condition=="R0_REF_ONLY" else "E1"
        return replace(resolve_config(protocol,control),reference=ReferenceStressFusionConfig(enabled=True))
    if condition in ("E0","E1","E2","E3","E4"):
        stress=next(c.stress for c in protocol.conditions if c.name==condition)
        return replace(protocol.base_model,stress=stress,architecture_variant="baseline")
    if condition in ARCHITECTURES:
        return replace(protocol.base_model,stress=StressFusionConfig(),architecture_variant=condition)
    raise ValueError("Unknown single experiment condition")


def changed_prefixes(config):
    variant=config.architecture_variant
    branches=[]
    if config.stress.active:branches.append("input_encoder.stress_adapter.")
    if config.reference.enabled:branches.append("input_encoder.reference_embedding.")
    if branches:return tuple(branches)
    if variant in ("A1_BiLSTM","A4_NO_LSTM"):return ("phoneme_level.lstm.",)
    if variant=="A2_GRU":return ("phoneme_level.lstm.","phoneme_level.gru.")
    if variant=="A3_CNN_K5":
        return tuple(f"{branch}.conv_block.blocks.{i}.conv2.weight" for branch in ("phoneme_unit_cga","word_level") for i in range(config.conv_depth))
    if variant=="A4_NO_CNN":return ("phoneme_unit_cga.conv_block.","word_level.conv_block.")
    if variant=="A4_NO_GATED_ATTENTION":
        return tuple("phoneme_unit_cga.gate_"+k+"." for k in ("i","r","t"))+tuple("word_level.score_gate_"+k+"." for k in ("T","I","R"))
    return ()


def make_paired_model(config,seed):
    if not isinstance(config,HierDRNRuntimeConfig) or type(seed) is not int or seed not in (42,43,44):
        raise ValueError("Expected validated config and preregistered seed42/43/44")
    baseline_config=replace(config,stress=StressFusionConfig(),architecture_variant="baseline",reference=ReferenceStressFusionConfig())
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(seed);baseline=HierDRNModel.from_config(baseline_config)
    before=baseline.state_dict();prefixes=changed_prefixes(config)
    if not prefixes:
        return baseline,dict(seed=seed,component_seed=None,copied=sorted(before),initialized=[],removed=[],changed_shapes={},allowed_prefixes=[])
    # Mode changes eligibility, not adapter initialization. CPU-only seeding
    # leaves the official CUDA dropout generator at the selected frozen seed.
    component_seed=int.from_bytes(hashlib.sha256(f"hierdrn-component-v1:{seed}:{config.architecture_variant}:{config.stress.adapter_type}".encode()).digest()[:4],"big")
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(component_seed);model=HierDRNModel.from_config(config)
    current=model.state_dict();copied=[];initialized=[];removed=[];shapes={}
    affected=lambda key:any(key.startswith(p) for p in prefixes)
    for key in set(before)|set(current):
        if affected(key):
            if key in current:initialized.append(key)
            if key not in current:removed.append(key)
            if key in current and key in before and current[key].shape!=before[key].shape:
                shapes[key]=dict(before=list(before[key].shape),after=list(current[key].shape))
        else:
            if key not in before or key not in current or before[key].shape!=current[key].shape:
                raise RuntimeError("Unexpected unmatched common tensor: "+key)
            current[key]=before[key].clone();copied.append(key)
    model.load_state_dict(current,strict=True)
    loaded=model.state_dict()
    for key in copied:
        if not torch.equal(loaded[key],before[key]):raise RuntimeError("Common initialization drift: "+key)
    validate_structure(model,config)
    return model,dict(seed=seed,component_seed=component_seed,copied=sorted(copied),initialized=sorted(initialized),
        removed=sorted(removed),changed_shapes=shapes,allowed_prefixes=list(prefixes))


def validate_structure(model,config):
    from .reference_stress_embedding import ReferenceStressEmbedding
    branch=getattr(model.input_encoder,"reference_embedding",None)
    if getattr(model.input_encoder,"reference_config",ReferenceStressFusionConfig())!=config.reference:raise ValueError("Reference config mismatch")
    if config.reference.enabled:
        if not isinstance(branch,ReferenceStressEmbedding) or branch.embedding_dim!=config.hidden_dim:
            raise ValueError("Reference embedding structure mismatch")
    elif branch is not None:raise ValueError("Disabled reference branch must not create parameters")
    variant=config.architecture_variant
    if getattr(model,"architecture_variant","baseline")!=variant:raise ValueError("Architecture metadata mismatch")
    p=model.phoneme_level
    if variant=="A2_GRU":
        if not isinstance(getattr(p,"gru",None),nn.GRU) or hasattr(p,"lstm"):raise ValueError("GRU implementation mismatch")
        recurrent=p.gru
    elif variant=="A4_NO_LSTM":
        if any(isinstance(m,(nn.LSTM,nn.GRU)) for m in p.modules()):raise ValueError("Removed recurrent operator remains")
        recurrent=None
    else:
        recurrent=getattr(p,"lstm",None)
        if not isinstance(recurrent,nn.LSTM) or recurrent.bidirectional!=(variant=="A1_BiLSTM"):
            raise ValueError("Recurrent direction/type mismatch")
    if recurrent is not None:
        width=config.hidden_dim//2 if variant=="A1_BiLSTM" else config.hidden_dim
        if (recurrent.input_size,recurrent.hidden_size,recurrent.num_layers,recurrent.batch_first)!=(config.hidden_dim,width,1,True):
            raise ValueError("Recurrent dimension mismatch")
    for branch,names in ((model.phoneme_unit_cga,("gate_i","gate_r","gate_t")),
                          (model.word_level,("score_gate_T","score_gate_I","score_gate_R"))):
        if variant=="A4_NO_CNN":
            if not isinstance(branch.conv_block,ZeroConvBranch) or list(branch.conv_block.parameters()):raise ValueError("NO_CNN must use parameter-free zeros")
        else:
            if not isinstance(branch.conv_block,CGAConvBlock) or len(branch.conv_block.blocks)!=config.conv_depth:raise ValueError("Convolution depth mismatch")
            for block in branch.conv_block.blocks:
                c=block['conv2'];kernel=5 if variant=="A3_CNN_K5" else 3
                if (c.kernel_size,c.padding,c.stride,c.dilation,c.groups,c.in_channels,c.out_channels)!=((kernel,),(kernel//2,),(1,),(1,),config.hidden_dim*config.conv_expansion,config.hidden_dim*config.conv_expansion,config.hidden_dim*config.conv_expansion):
                    raise ValueError("Depthwise convolution configuration mismatch")
                if block['conv1'].out_channels!=config.hidden_dim*config.conv_expansion*2:raise ValueError("Pointwise channels mismatch")
        for name in names:
            if (getattr(branch,name) is None)!=(variant=="A4_NO_GATED_ATTENTION"):raise ValueError("Gate removal scope mismatch")


def resolve_unified_config(config):
    """Explicit V2 bridge; never changes or promotes a V1 experiment."""
    from hierdrn.experiments.unified_config import UnifiedExperimentConfig, ResolvedExperiment
    if type(config) is UnifiedExperimentConfig:
        return config.resolve()
    if type(config) is not ResolvedExperiment:
        raise ValueError("Expected a Unified V2 configuration")
    return config


def unified_model_spec(config):
    from hierdrn.experiments.unified_config import FIXED_SETTINGS
    config = resolve_unified_config(config)
    return dict(fixed_settings=dict(FIXED_SETTINGS), feature=config.feature.to_dict(),
                architecture=config.architecture.to_dict())


def validate_unified_structure(model, config):
    """Validate effective V2 choices against real operators, including removed ones."""
    from hierdrn.experiments.unified_config import FIXED_SETTINGS
    from .reference_stress_embedding import ReferenceStressEmbedding
    config = resolve_unified_config(config)
    f, a, feature = FIXED_SETTINGS, config.architecture, config.feature
    actual_spec = json.dumps(getattr(model, 'unified_model_spec', None), sort_keys=True, allow_nan=False)
    expected_spec = json.dumps(unified_model_spec(config), sort_keys=True, allow_nan=False)
    if (getattr(model, 'architecture_variant', None) != 'unified_v2' or actual_spec != expected_spec):
        raise ValueError("Unified model metadata differs from effective configuration")

    def require(ok, message):
        if not ok:
            raise ValueError(message)

    def linear(module, n_in, n_out):
        require(isinstance(module, nn.Linear) and module.in_features == n_in
                and module.out_features == n_out and module.bias is not None,
                'Unified Linear dimension/bias mismatch')

    def transformer(module, layers):
        require(isinstance(module, nn.TransformerEncoder) and len(module.layers) == layers,
                'Unified Transformer layer count mismatch')
        for layer in module.layers:
            require(layer.self_attn.embed_dim == 128 and layer.self_attn.num_heads == 4
                    and layer.self_attn.batch_first and layer.self_attn.dropout == f['dropout']
                    and layer.linear1.in_features == 128 and layer.linear1.out_features == 256
                    and layer.linear2.in_features == 256 and layer.linear2.out_features == 128
                    and layer.dropout.p == f['dropout'], 'Unified Transformer settings mismatch')

    require((model.gop_dim, model.phone_vocab_size, model.hidden_dim, model.num_classes)
            == (84, 43, 128, 3), 'Unified model dimensions mismatch')
    encoder = model.input_encoder
    linear(encoder.audio_proj, 84, 128)
    require(isinstance(encoder.phone_emb, nn.Embedding)
            and (encoder.phone_emb.num_embeddings, encoder.phone_emb.embedding_dim,
                 encoder.phone_emb.padding_idx) == (43, 128, 0), 'Unified phone embedding mismatch')
    require(encoder.dropout.p == f['dropout'] and encoder.fusion_norm.normalized_shape == (128,),
            'Unified input normalization/dropout mismatch')
    transformer(encoder.transformer_encoder, 2)
    for name in ('proj_x1', 'proj_x2', 'proj_x3'):
        linear(getattr(encoder, name), 128, 128)

    expected_stress = StressFusionConfig(enabled=feature.lpr_enabled,
        stress_mode=feature.stress_mode, adapter_type=feature.adapter_type or 'linear',
        mlp_hidden_dim=32, scale=f['stress_scale'])
    require(encoder.stress_config == expected_stress, 'Unified stress policy mismatch')
    adapter = encoder.stress_adapter
    if feature.lpr_enabled:
        from .stress_lpr_adapter import StressLPRAdapter
        require(isinstance(adapter, StressLPRAdapter) and adapter.hidden_dim == 128
                and adapter.config.mode == feature.stress_mode and adapter.config.enabled
                and adapter.config.adapter_type == feature.adapter_type and adapter.config.bias
                and adapter.config.mlp_hidden_dim == 32, 'Unified adapter config mismatch')
        if feature.adapter_type == 'linear':
            linear(adapter.projection, 2, 128)
        else:
            require(isinstance(adapter.projection, nn.Sequential) and len(adapter.projection) == 3
                    and type(adapter.projection[1]) is nn.GELU
                    and adapter.projection[1].approximate == 'none', 'Unified MLP structure mismatch')
            linear(adapter.projection[0], 2, 32)
            linear(adapter.projection[2], 32, 128)
    else:
        require(adapter is None, 'Disabled adapter must not create parameters')
    require(encoder.reference_config == ReferenceStressFusionConfig(feature.reference_enabled, .1),
            'Unified reference policy mismatch')
    reference = encoder.reference_embedding
    if feature.reference_enabled:
        require(isinstance(reference, ReferenceStressEmbedding) and reference.embedding_dim == 128
                and (reference.embedding.num_embeddings, reference.embedding.embedding_dim,
                     reference.embedding.padding_idx) == (5, 128, 0), 'Unified reference table mismatch')
    else:
        require(reference is None, 'Disabled reference must not create parameters')

    p = model.phoneme_level
    require(p.recurrent_type == a.recurrent_type, 'Unified recurrent metadata mismatch')
    if a.recurrent_type == 'none':
        require(not any(isinstance(m, (nn.LSTM, nn.GRU)) for m in p.modules()),
                'Removed recurrent operator remains')
    else:
        is_gru = a.recurrent_type == 'gru'
        recurrent = getattr(p, 'gru' if is_gru else 'lstm', None)
        require(isinstance(recurrent, nn.GRU if is_gru else nn.LSTM), 'Unified recurrent type mismatch')
        require(not hasattr(p, 'lstm' if is_gru else 'gru'), 'Unexpected second recurrent operator')
        require((recurrent.input_size, recurrent.hidden_size, recurrent.num_layers,
                 recurrent.batch_first, recurrent.bidirectional)
                == (128, a.recurrent_hidden_per_direction, 1, True, a.recurrent_type == 'bilstm'),
                'Unified recurrent dimensions/direction mismatch')
    require(p.phn_strategy_tokens.shape == (3, 128) and p.mhsa.embed_dim == 128
            and p.mhsa.num_heads == 4 and p.mhsa.batch_first, 'Unified phoneme context mismatch')
    linear(model.phn_score_head, 128, 1)
    for branch, gate_names, tf_name in (
            (model.phoneme_unit_cga, ('gate_i', 'gate_r', 'gate_t'), 'global_encoder'),
            (model.word_level, ('score_gate_T', 'score_gate_I', 'score_gate_R'), 'cga_encoder')):
        transformer(getattr(branch, tf_name), 3)
        conv = branch.conv_block
        if not a.use_cnn:
            require(isinstance(conv, ZeroConvBranch) and not list(conv.parameters()),
                    'Removed CNN must be parameter-free zero branch')
        else:
            require(isinstance(conv, CGAConvBlock) and len(conv.blocks) == 3,
                    'Unified convolution depth/type mismatch')
            require(conv.operator == a.cnn_operator, 'Unified convolution operator metadata mismatch')
            for block in conv.blocks:
                for key, in_c, out_c, kernel, padding, groups in (
                        ('conv1', 128, 512, 1, 0, 1),
                        ('conv2', 256, 256, a.cnn_kernel_size, a.cnn_kernel_size // 2, 256),
                        ('conv3', 256, 128, 1, 0, 1)):
                    c = block[key]
                    if key == 'conv2' and a.cnn_operator == 'conv2d_time_feature':
                        require(isinstance(c, nn.Conv2d)
                                and (c.in_channels,c.out_channels,c.groups,c.kernel_size,c.padding,c.stride,c.dilation)
                                == (1,1,1,(kernel,kernel),(padding,padding),(1,1),(1,1)),
                                'Unified Conv2d time/feature geometry mismatch')
                        continue
                    require(isinstance(c, nn.Conv1d)
                            and (c.in_channels, c.out_channels, c.kernel_size, c.padding,
                                 c.groups, c.stride, c.dilation) ==
                            (in_c, out_c, (kernel,), (padding,), groups, (1,), (1,)),
                            'Unified convolution geometry mismatch')
        for name in gate_names:
            gate = getattr(branch, name)
            if a.use_gated_attention:
                linear(gate, 384, 128)
            else:
                require(gate is None, 'Removed feature gate remains')
    require(model.word_level.bound_scores is True, 'Unified scores must be bounded')
    for name in ('pred_I', 'pred_R', 'pred_T'):
        linear(getattr(model.word_level, name), 128, 1)


def make_unified_model(config):
    """Pair shared tensors to V1 BASE; seed each new component independently on CPU.

    Does not construct optimizers, update weights, use datasets, or seed CUDA.
    V2 optional branch seeds intentionally differ from the historical V1 scheme.
    """
    config = resolve_unified_config(config)
    a, feature, seed = config.architecture, config.feature, config.seed
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(seed)
        baseline = HierDRNModel.from_config(HierDRNRuntimeConfig(84, 43))
    before = baseline.state_dict()
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(0)
        model = HierDRNModel.from_unified_config(config)
    prefixes, components = [], {}
    if a.recurrent_type != 'lstm':
        prefixes.extend(('phoneme_level.lstm.', 'phoneme_level.gru.'))
        if a.recurrent_type != 'none':
            components['recurrent:' + a.recurrent_type] = [
                model.phoneme_level.gru if a.recurrent_type == 'gru' else model.phoneme_level.lstm]
    for branch_name in ('phoneme_unit_cga', 'word_level'):
        branch = getattr(model, branch_name)
        if not a.use_cnn:
            prefixes.append(branch_name + '.conv_block.')
        elif a.cnn_operator == 'conv2d_time_feature':
            for i, block in enumerate(branch.conv_block.blocks):
                name = f'{branch_name}.conv_block.blocks.{i}.conv2'
                prefixes.append(name + '.')
                components[f'conv2d_time_feature_k{a.cnn_kernel_size}:' + name] = [block['conv2']]
        elif a.cnn_kernel_size == 5:
            for i, block in enumerate(branch.conv_block.blocks):
                name = f'{branch_name}.conv_block.blocks.{i}.conv2'
                prefixes.append(name + '.weight')
                components['kernel5:' + name] = [block['conv2']]
    if not a.use_gated_attention:
        prefixes.extend('phoneme_unit_cga.gate_' + name + '.' for name in ('i', 'r', 't'))
        prefixes.extend('word_level.score_gate_' + name + '.' for name in ('T', 'I', 'R'))
    if feature.lpr_enabled:
        prefixes.append('input_encoder.stress_adapter.')
        components['stress_adapter:' + feature.adapter_type] = [
            m for m in model.input_encoder.stress_adapter.projection.modules() if isinstance(m, nn.Linear)]
    if feature.reference_enabled:
        prefixes.append('input_encoder.reference_embedding.')
        components['reference_embedding'] = [model.input_encoder.reference_embedding.embedding]
    component_seeds = {}
    for name, modules in components.items():
        number = int.from_bytes(hashlib.sha256(f'hierdrn-unified-v2:{seed}:{name}'.encode()).digest()[:4], 'big')
        component_seeds[name] = number
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(number)
            for module in modules:
                module.reset_parameters()
    current = model.state_dict()
    copied, initialized, removed, changed_shapes = [], [], [], {}
    for key in sorted(set(before) | set(current)):
        if any(key.startswith(prefix) for prefix in prefixes):
            if key in current:
                initialized.append(key)
            if key not in current:
                removed.append(key)
            if key in before and key in current and before[key].shape != current[key].shape:
                changed_shapes[key] = dict(before=list(before[key].shape), after=list(current[key].shape))
        else:
            if key not in before or key not in current or before[key].shape != current[key].shape:
                raise ValueError('Unexpected unmatched V2 common tensor: ' + key)
            current[key] = before[key].clone()
            copied.append(key)
    model.load_state_dict(current, strict=True)
    loaded = model.state_dict()
    for key in copied:
        if not torch.equal(loaded[key], before[key]):
            raise ValueError('Unified common initialization drift: ' + key)
    validate_unified_structure(model, config)
    return model, dict(scheme='unified_v2_independent_components_v1', seed=seed,
        component_seeds=component_seeds, copied=copied, initialized=initialized,
        removed=removed, changed_shapes=changed_shapes, allowed_prefixes=sorted(prefixes),
        model_fingerprint=config.model_fingerprint, study_status=config.study_status)
