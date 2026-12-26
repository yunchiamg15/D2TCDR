"""Shared configuration for replacement-only experiments and the score probe."""
FACTOR_METHODS = {'factor_agent', 'factor_equal', 'factor_random', 'factor_agent_no_source'}
FACTOR_LEARNED = {'factor_agent', 'factor_agent_no_source'}
FACTOR_NAMES = ('F1_ReplaceRel', 'F2_CandidateRecentRel', 'F3_PretrainedCandidateRecentRel')
FACTOR_MODEL_NAMES = dict(factor_agent='HighHPR_FactorSimpleAgent',
    factor_equal='HighHPR_FactorSimpleEqual', factor_random='HighHPR_FactorSimpleRandom',
    factor_agent_no_source='HighHPR_FactorSimpleAgent_NoS3F3')


def add_factor_arguments(parser):
    parser.add_argument('--candidate_temperature', type=float, default=.2,
                        help='Softmax temperature over replacement candidates, not factor weights')


def validate_factor_arguments(args):
    import math
    if not math.isfinite(args.candidate_temperature) or args.candidate_temperature <= 0:
        raise ValueError('candidate_temperature must be finite and positive')


def factor_settings(args):
    from .pretrained_relations import REPRESENTATION_VERSION
    use_source = args.method != 'factor_agent_no_source'
    return dict(variant='pretrained_recent_v2',
                factors=list(FACTOR_NAMES if use_source else FACTOR_NAMES[:2]),
                state=['marked_history_GRU', 'OldRecentRel']
                    + (['PretrainedOldRecentRel'] if use_source else []),
                candidate_temperature=args.candidate_temperature,
                pretrained_representation=REPRESENTATION_VERSION if use_source else None,
                preserve_recent=args.preserve_recent, replacement_topk=args.replacement_topk,
                min_cooccurrence=args.min_cooccurrence, agent_lr=args.agent_lr,
                agent_hidden=args.agent_hidden,
                candidate_policy='uniform' if args.method == 'factor_random' else 'softmax_weighted_scores')
