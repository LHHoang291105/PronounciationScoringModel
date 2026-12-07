"""Strict JSON contract for the reviewed Word-MSE + phone-quality CE study.

This is a new experiment version. Old frozen V2 protocols are not rewritten.
"""
from dataclasses import asdict, dataclass, field, fields
import hashlib
import json
import math
import re


def require(ok, message):
    if not ok:
        raise ValueError(message)


def probability(value, name):
    require(type(value) in (int, float) and math.isfinite(value) and
            value in (0., .1, .2), name + ': choose 0, 0.1 or 0.2 (0 disables dropout)')


@dataclass(frozen=True)
class CGAOptions:
    fusion_use_layernorm: bool = True
    fusion_dropout: float = .1
    use_cnn: bool = True
    cnn_operator: str = 'conv1d'
    cnn_kernel_size: int = 3
    cnn_input_kernel_size: int = 1
    cnn_output_kernel_size: int = 1
    conv_depth: int = 3
    transformer_layers: int = 3
    use_gates: bool = True
    context_use_residual: bool = True
    context_use_layernorm: bool = True
    context_dropout: float = .1

    def __post_init__(self):
        for name in ('fusion_use_layernorm', 'use_cnn', 'use_gates',
                     'context_use_residual', 'context_use_layernorm'):
            require(type(getattr(self, name)) is bool, name + ' must be bool')
        for name in ('fusion_dropout', 'context_dropout'):
            probability(getattr(self, name), name)
        require(self.cnn_operator in ('conv1d', 'conv2d_time_feature'), 'Unknown CNN operator')
        for name in ('cnn_input_kernel_size', 'cnn_output_kernel_size'):
            require(type(getattr(self,name)) is int and getattr(self,name) in (1,3), 'Invalid '+name)
        for name, allowed in (('cnn_kernel_size', (3, 5)), ('conv_depth', (1, 2, 3)),
                              ('transformer_layers', (1, 2, 3))):
            require(type(getattr(self, name)) is int and getattr(self, name) in allowed, 'Invalid ' + name)

    def model_kwargs(self):
        return dict(kernel_size=self.cnn_kernel_size, use_cnn=self.use_cnn,
            input_kernel_size=self.cnn_input_kernel_size, output_kernel_size=self.cnn_output_kernel_size,
            use_gates=self.use_gates, cnn_operator=self.cnn_operator,
            conv_depth=self.conv_depth, cga_tf_layers=self.transformer_layers,
            fusion_use_layernorm=self.fusion_use_layernorm, fusion_dropout=self.fusion_dropout,
            context_use_residual=self.context_use_residual,
            context_use_layernorm=self.context_use_layernorm, context_dropout=self.context_dropout)


@dataclass(frozen=True)
class ReviewedConfig:
    schema: str = 'hierdrn_word_class_v1'
    transformer_type: str = 'standard'
    input_transformer_layers: int = 2
    input_fusion_use_layernorm: bool = True
    input_fusion_dropout: float = .1
    use_phone_embedding: bool = True
    phone_recurrent_type: str = 'lstm'
    phone_use_cat_projection: bool = False
    phone_use_residual: bool = True
    phone_use_layernorm: bool = True
    phone_use_mhsa: bool = True
    phone_dropout: float = .1
    unit: CGAOptions = field(default_factory=CGAOptions)
    word: CGAOptions = field(default_factory=CGAOptions)
    word_project_before_cga: bool = True
    stress_mode: str = 'none'
    stress_scale: float = .1
    adapter_type: str = 'mlp'
    use_reference_stress: bool = False
    use_class_head: bool = True
    word_loss_weight: float = .8
    class_loss_weight: float = .2
    seed: int = 42
    epochs: int = 50
    run_name: str = 'WordClass_GOP_seed42'

    def __post_init__(self):
        require(self.schema == 'hierdrn_word_class_v1', 'Unknown experiment schema')
        require(self.transformer_type in ('standard', 'dca'), 'Unknown Transformer type')
        require(type(self.input_transformer_layers) is int and self.input_transformer_layers in (1, 2, 3), 'Input layers: 1/2/3')
        for name in ('input_fusion_use_layernorm', 'use_phone_embedding', 'phone_use_cat_projection', 'phone_use_residual',
                     'phone_use_layernorm', 'phone_use_mhsa', 'word_project_before_cga', 'use_reference_stress', 'use_class_head'):
            require(type(getattr(self, name)) is bool, name + ' must be bool')
        for name in ('input_fusion_dropout', 'phone_dropout'):
            probability(getattr(self, name), name)
        require(type(self.unit) is CGAOptions and type(self.word) is CGAOptions, 'Expected CGAOptions')
        require(self.phone_recurrent_type in ('lstm', 'bilstm', 'gru', 'none'), 'Unknown recurrent')
        require(self.stress_mode in ('none', 'multi_only', 'all_nucleus_tagged'), 'Unknown stress mode')
        require(type(self.stress_scale) in (int, float) and math.isfinite(self.stress_scale)
                and self.stress_scale >= 0, 'Stress scale must be finite and nonnegative')
        require(self.adapter_type in ('linear', 'mlp'), 'Unknown adapter')
        for name in ('word_loss_weight', 'class_loss_weight'):
            v = getattr(self, name)
            require(type(v) in (int, float) and math.isfinite(v) and v >= 0, 'Invalid loss weight')
        require(self.word_loss_weight > 0, 'Word supervision is required')
        require((self.use_class_head and self.class_loss_weight > 0) or
                (not self.use_class_head and self.class_loss_weight == 0), 'Class head/weight mismatch')
        require(type(self.seed) is int and self.seed in (42, 43, 44, 45, 46), 'Seed: 42/43/44/45/46')
        require(type(self.epochs) is int and 1 <= self.epochs <= 50, 'Epochs: 1..50')
        require(type(self.run_name) is str and re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_-]{0,59}', self.run_name), 'Unsafe run name')
        require(self.run_name.upper() not in {'CON', 'PRN', 'AUX', 'NUL',
            *[f'COM{i}' for i in range(1, 10)], *[f'LPT{i}' for i in range(1, 10)]}, 'Reserved run name')

    def to_dict(self):
        result=asdict(self)
        if result['use_phone_embedding']:result.pop('use_phone_embedding')
        # Preserve all pre-scale-option config JSON and fingerprints exactly.
        if result['stress_scale']==.1:result.pop('stress_scale')
        if result['transformer_type']=='standard':result.pop('transformer_type')
        # Keep legacy contracts/fingerprints byte-identical when MHSA is enabled.
        if result['phone_use_mhsa']:result.pop('phone_use_mhsa')
        # Preserve the exact legacy JSON/fingerprint when both outer kernels are1.
        for branch in ('unit','word'):
            for key in ('cnn_input_kernel_size','cnn_output_kernel_size'):
                if result[branch][key]==1:result[branch].pop(key)
        return result

    def to_json(self):
        return json.dumps(self.to_dict(), sort_keys=True, indent=2, allow_nan=False)

    @classmethod
    def from_dict(cls, data):
        allowed={f.name for f in fields(cls)}
        require(type(data) is dict and allowed-{'phone_use_mhsa','transformer_type','stress_scale','use_phone_embedding'} <= set(data) <= allowed, 'Missing/unsupported config field')
        data = dict(data)
        for name in ('unit', 'word'):
            value = data[name]
            optional={'cnn_input_kernel_size','cnn_output_kernel_size'}
            allowed={f.name for f in fields(CGAOptions)}
            require(type(value) is dict and allowed-optional <= set(value) <= allowed, 'Missing/unsupported CGA field')
            data[name] = CGAOptions(**value)
        return cls(**data)

    @classmethod
    def from_json(cls, value):
        def pairs(items):
            result = {}
            for k, v in items:
                require(k not in result, 'Duplicate JSON key')
                result[k] = v
            return result
        def bad(value):
            raise ValueError('Nonfinite JSON value: ' + value)
        return cls.from_dict(json.loads(value, object_pairs_hook=pairs, parse_constant=bad))

    @property
    def fingerprint(self):
        return hashlib.sha256(self.to_json().encode()).hexdigest()
