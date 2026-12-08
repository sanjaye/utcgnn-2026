"""Command line: `python -m utcgnn [global options] <command> [options]`.

Global options (before the command): --players, --matches, --include-flagged, --through-season.

    profile                data audit; --export-graph writes the graph as CSVs
    train                  player-graph R-GCN + GraphSAGE and baselines (Task 1 by default;
                           --task score-class for Task 2 as 14 classes; --decoder sum|concat|mean)
    train-hetero           player–set R-GCN / GraphSAGE / GATv2 over several seeds (same --task options)
    xgboost                XGBoost baseline (Task 1, or --task score)
    score-baselines        Task 2 game-share baselines (older formulation)
    score-class-baselines  Task 2 14-class logistic regression and XGBoost
    task3                  cold-start evaluation: rolling | simulate | report
    ranking                held-out-player ranking evaluation: run | report
    sample-inputs          save a readable sample of the model inputs
    predict, predict-day   win probabilities for one match or a whole game-day lineup

Each command's options: `python -m utcgnn <command> --help`.
"""
import argparse
import json
import sys
from datetime import datetime
from pathlib import Path

import pandas as pd

from .data import export_graph, load_data, season_splits, through_season
from .experiment import run_experiment
from .models import DECODERS
from .reporting import log_train
from .inference import load_inference_context, predict_teams
from .matchday import (
    load_matchday_groups,
    load_name_registry,
    predict_matchday,
    unassigned_player_ids,
)


def main():
    """Parse the command line and run one command."""
    parser = argparse.ArgumentParser(description='Session-causal UTC doubles graph modeling')
    parser.add_argument('--players',default='data/morphed_players.xlsx')
    parser.add_argument('--matches',default='data/morphed_matches.csv')
    parser.add_argument('--include-flagged',action='store_true',help='Explicit data-quality sensitivity analysis')
    # Task 3 rolling folds: drop every season after this one, so it becomes the test season
    # (and the one before it validation). Off by default: all seasons are used.
    parser.add_argument('--through-season',default=None,metavar='SEASON',
                        help='Use only seasons up to and including SEASON, e.g. 2025-Jan-Jun')
    commands = parser.add_subparsers(dest='command',required=True)
    p = commands.add_parser('profile')
    p.add_argument('--export-graph',metavar='DIRECTORY')
    p = commands.add_parser('train')
    p.add_argument('--output',default=None,
                   help='Default: artifacts/main for the sum decoder, artifacts/main_<decoder> otherwise')
    # Team decoder switch: 'sum' (original) adds partner embeddings; 'concat' concatenates
    # them and applies a linear layer back to the embedding size. See models.DECODERS.
    p.add_argument('--decoder',choices=DECODERS,default='sum')
    p.add_argument('--log',default='reports/experiments.md',help='Markdown results log to update')
    p.add_argument('--no-log',action='store_true',help='Do not update the results log')
    p.add_argument('--epochs',type=int,default=60)
    p.add_argument('--seed',type=int,default=42)
    p.add_argument('--rolling',action='store_true',help='Also evaluate earlier expanding-window season folds')
    # Task 2 on the player graph: same models and decoders, loss on team A's share of games.
    p.add_argument('--task',choices=['win','score','score-class'],default='win',
                   help="'win' (Task 1, default), 'score' (Task 2, team A's share of games) or 'score-class' "
                        "(Task 2 as 14 set-score classes); the Task 2 options run --seeds seeds")
    p.add_argument('--seeds',type=int,default=5,help="'--task score' only: number of seeds, starting at --seed")
    # Player–set graph from the project proposal, built with PyTorch Geometric (imported
    # only for this command, so the other commands do not need it installed).
    p = commands.add_parser('train-hetero',help='PyG R-GCN / GraphSAGE / GATv2 on the player-set graph, over several seeds')
    p.add_argument('--models',nargs='+',choices=['rgcn','sage','gat'],default=['rgcn','sage'])
    p.add_argument('--seeds',type=int,default=5,help='Number of seeds, starting at --seed')
    p.add_argument('--seed',type=int,default=42)
    p.add_argument('--epochs',type=int,default=200)
    p.add_argument('--hidden',type=int,default=32)
    p.add_argument('--layers',type=int,default=4)
    p.add_argument('--heads',type=int,default=4,help='Attention heads for --models gat')
    p.add_argument('--dropout',type=float,default=0.1)
    p.add_argument('--device',default='auto',help="'auto' (GPU if available), 'cuda' or 'cpu'")
    p.add_argument('--task',choices=['win','score','score-class'],default='win',
                   help="'win' (Task 1, P(A wins)), 'score' (Task 2, team A's share of games) or "
                        "'score-class' (Task 2 as 14 classes: winner and set score)")
    p.add_argument('--extra-features',action='store_true',
                   help='Add USTA NTRP + has_ntrp to player nodes and 8 AM weather to past-set and target nodes')
    p.add_argument('--ntrp-file',default='data/player_usta_ratings.xlsx',help='Ratings sheet for --extra-features')
    p.add_argument('--weather-dir',default='data/la_weather_hourly',help='Hourly weather CSVs for --extra-features')
    p.add_argument('--output',default=None,
                   help='Default: artifacts/hetero_<model>[_ntrp_weather], with _score or _score_class appended for Task 2')
    p.add_argument('--log',default='reports/experiments.md',help='Markdown results log to update')
    p.add_argument('--no-log',action='store_true',help='Do not update the results log')
    p = commands.add_parser('xgboost',help='XGBoost baseline on the same features and splits, tuned by CV on train')
    p.add_argument('--task',choices=['win','score'],default='win',
                   help="'win' (Task 1) or 'score' (Task 2, team A's share of games)")
    p.add_argument('--output',default=None,help='Default: artifacts/xgboost, or artifacts/xgboost_score')
    p.add_argument('--n-iter',type=int,default=60,help='Randomized-search candidates')
    p.add_argument('--cv-folds',type=int,default=3)
    p.add_argument('--seed',type=int,default=42)
    p.add_argument('--log',default='reports/experiments.md',help='Markdown results log to update')
    p.add_argument('--no-log',action='store_true',help='Do not update the results log')
    p = commands.add_parser('score-baselines',help="Task 2: constant 0.5 and logistic regression on team A's game share")
    p.add_argument('--output',default='artifacts/score_baselines')
    p.add_argument('--log',default='reports/experiments.md',help='Markdown results log to update')
    p.add_argument('--no-log',action='store_true',help='Do not update the results log')
    p = commands.add_parser('score-class-baselines',
                            help='Task 2 as 14 classes: multinomial logistic regression and XGBoost with NTRP and weather')
    p.add_argument('--output',default='artifacts/score_class_baselines')
    p.add_argument('--n-iter',type=int,default=60,help='XGBoost randomized-search candidates')
    p.add_argument('--cv-folds',type=int,default=3)
    p.add_argument('--seed',type=int,default=42)
    p.add_argument('--ntrp-file',default='data/player_usta_ratings.xlsx')
    p.add_argument('--weather-dir',default='data/la_weather_hourly')
    p.add_argument('--log',default='reports/experiments.md',help='Markdown results log to update')
    p.add_argument('--no-log',action='store_true',help='Do not update the results log')
    # Task 3 (cold start): see utcgnn/cold_start.py. 'rolling' scores the folds trained by
    # scripts/task3_rolling_folds.sh; 'simulate' erases random test players' history.
    p = commands.add_parser('task3',help='Task 3: cold-start evaluation of every Task 1 and Task 2 model')
    p.add_argument('mode',choices=['rolling','simulate','report'])
    p.add_argument('--draws',type=int,default=5,help="'simulate': number of random player groups")
    p.add_argument('--players-per-draw',type=int,default=10,help="'simulate': players whose history is erased")
    p.add_argument('--seed',type=int,default=2026,help="'simulate': seed of the first draw")
    p.add_argument('--report',default='reports/task3_tables.md',help='Markdown file for the Task 3 tables')
    # Ranking evaluation (utcgnn/ranking.py): players held out of training, ranked by predicted points.
    p = commands.add_parser('ranking',help='Rank players held out of training by the Task 2 player–set R-GCN')
    p.add_argument('mode',choices=['run','report'])
    p.add_argument('--draw',type=int,default=None,help="'run': only this draw (for running draws in parallel)")
    p.add_argument('--models',nargs='+',default=None,help='Model names from utcgnn.ranking.MODELS (e.g. ps_rgcn_nw pg_rgcn_mean)')
    p.add_argument('--draws',type=int,default=5)
    p.add_argument('--seed',type=int,default=2026,help='Seed of the first draw')
    p.add_argument('--report',default='reports/ranking_tables.md')
    # Readable sample of the preprocessed GNN inputs (both graphs); needs PyG for the hetero part.
    p = commands.add_parser('sample-inputs',help='Save the model inputs for a few sets to CSV/.pt files')
    p.add_argument('--output',default='data/sample_model_inputs')
    p.add_argument('--n',type=int,default=10,help='Number of sets, taken from the first date of --split')
    p.add_argument('--split',choices=['train','validation','test'],default='validation')
    p = commands.add_parser('predict')
    p.add_argument('--checkpoint',default='artifacts/main/rgcn.pt')
    p.add_argument('--date',required=True,help='Session date, YYYY-MM-DD; use strictly earlier history')
    p.add_argument('--team-a',nargs=2,required=True)
    p.add_argument('--team-b',nargs=2,required=True)
    p = commands.add_parser('predict-day',help='Predict all doubles pairings for randomized court groups')
    p.add_argument('--checkpoint',default='artifacts/main/rgcn.pt')
    p.add_argument('--date',required=True,help='Match-day date, YYYY-MM-DD')
    p.add_argument('--groups',required=True,help='CSV with one court and four player IDs per row')
    p.add_argument('--names',default='data/players.csv',help='CSV containing player_id, original_name, pseudonym')
    p.add_argument('--output',default='artifacts/matchday_predictions.csv')
    p.add_argument('--unassigned-output',default='artifacts/matchday_unassigned_players.csv')
    args = parser.parse_args()
    players,matches,audit = load_data(args.players,args.matches,args.include_flagged)
    if args.through_season:
        matches,audit = through_season(matches,audit,args.through_season)
    if args.command == 'profile':
        if args.export_graph:
            export_graph(players,matches,args.export_graph)
        print(json.dumps(audit,indent=2))
    elif args.command == 'train' and args.task == 'score-class':
        from .score_class import run_graph_score_class
        output = args.output or ('artifacts/main_score_class' if args.decoder == 'sum'
                                 else f'artifacts/main_{args.decoder}_score_class')
        report = run_graph_score_class(players,matches,audit,output,args.epochs,
                                       tuple(range(args.seed,args.seed+args.seeds)),args.decoder,
                                       log_path=None if args.no_log else args.log,
                                       command=' '.join(['python -m utcgnn',*sys.argv[1:]]))
        print(json.dumps({'output':output,'selected_epochs':report['selected_epochs'],
                          **{k:{s:{m:v['class_summary'][s][m]['mean'] for m in ('class_log_loss','mae_score')}
                                for s in ('validation','test')} for k,v in report['models'].items()}},indent=2))
    elif args.command == 'train' and args.task == 'score':
        from .score import run_graph_score
        output = args.output or ('artifacts/main_score' if args.decoder == 'sum' else f'artifacts/main_{args.decoder}_score')
        report = run_graph_score(players,matches,audit,output,args.epochs,tuple(range(args.seed,args.seed+args.seeds)),
                                 args.decoder,log_path=None if args.no_log else args.log,
                                 command=' '.join(['python -m utcgnn',*sys.argv[1:]]))
        print(json.dumps({'output':output,'selected_epochs':report['selected_epochs'],
                          **{label:{s:{k:v['mean'] for k,v in row[s].items()} for s in ('validation','test')}
                             for label,row in report['rows'].items()}},indent=2))
    elif args.command == 'train':
        # Separate default folders per decoder, so an experiment never overwrites the main checkpoints.
        output = args.output or ('artifacts/main' if args.decoder == 'sum' else f'artifacts/main_{args.decoder}')
        report = run_experiment(players,matches,audit,output,args.epochs,args.seed,args.decoder)
        print(json.dumps({name:entry['test'] for name,entry in report['models'].items()},indent=2))
        if not args.no_log:
            log_train(args.log,report,output,' '.join(['python -m utcgnn',*sys.argv[1:]]),
                      datetime.now().strftime('%Y-%m-%d %H:%M'))
        if args.rolling:
            seasons = season_splits(matches)
            for end in range(3,len(seasons)):
                subset = matches[matches.season.isin(seasons[:end])].copy()
                fold_audit = dict(audit,used_sets=len(subset),seasons=subset.groupby('season').size().to_dict())
                run_experiment(players,subset,fold_audit,Path(output)/f'fold_{end}',args.epochs,args.seed,args.decoder)
    elif args.command == 'train-hetero':
        from .hetero_experiment import run_hetero, variant
        command = ' '.join(['python -m utcgnn',*sys.argv[1:]])
        ntrp = weather = None
        if args.extra_features:
            from .hetero_data import load_ntrp, load_weather
            ntrp = load_ntrp(args.ntrp_file,players.player_id.tolist())
            weather = load_weather(args.weather_dir,matches.session.unique())
        extra = variant(ntrp,weather)[0]
        for kind in args.models:
            task = args.task.replace('-','_')
            suffix = extra + {'win':'','score':'_score','score_class':'_score_class'}[task]
            report = run_hetero(players,matches,audit,args.output or f'artifacts/hetero_{kind}{suffix}',kind,
                                seeds=tuple(range(args.seed,args.seed+args.seeds)),epochs=args.epochs,
                                hidden=args.hidden,layers=args.layers,dropout=args.dropout,device=args.device,
                                log_path=None if args.no_log else args.log,command=command,task=task,
                                heads=args.heads,ntrp=ntrp,weather=weather)
            print(json.dumps({'model':report['model'],'device':report['device'],
                              'runtime_seconds':report['runtime_seconds'],
                              'selected_epochs':report['selected_epochs'],
                              **{s:{k:v['mean'] for k,v in report.get('class_summary',report['summary'])[s].items()}
                                 for s in ('validation','test')}},indent=2))
    elif args.command == 'xgboost' and args.task == 'score':
        from .xgboost_baseline import run_xgboost_score
        output = args.output or 'artifacts/xgboost_score'
        report = run_xgboost_score(players,matches,audit,output,args.n_iter,args.cv_folds,args.seed,
                                   log_path=None if args.no_log else args.log,
                                   command=' '.join(['python -m utcgnn',*sys.argv[1:]]))
        print(json.dumps({'output':output,'best_params':report['tuning']['best_params'],
                          'cv_mae_games':report['tuning']['best_cv_mae_games'],
                          **{split:report['rows']['XGBoost'][split] for split in ('validation','test')}},indent=2))
    elif args.command == 'xgboost':
        from .xgboost_baseline import run_xgboost
        args.output = args.output or 'artifacts/xgboost'
        report = run_xgboost(players,matches,audit,args.output,args.n_iter,args.cv_folds,args.seed,
                             log_path=None if args.no_log else args.log,
                             command=' '.join(['python -m utcgnn',*sys.argv[1:]]))
        print(json.dumps({'output':args.output,'best_params':report['tuning']['best_params'],
                          'cv_log_loss':report['tuning']['best_cv_log_loss'],
                          **{split:{k:report['metrics'][split][k] for k in ('accuracy','roc_auc','log_loss')}
                             for split in ('validation','test')}},indent=2))
    elif args.command == 'score-baselines':
        from .score import run_score_baselines
        report = run_score_baselines(players,matches,audit,args.output,log_path=None if args.no_log else args.log,
                                     command=' '.join(['python -m utcgnn',*sys.argv[1:]]))
        print(json.dumps({'output':args.output,**report['rows']},indent=2))
    elif args.command == 'score-class-baselines':
        from .hetero_data import load_ntrp, load_weather
        from .score_class_baselines import run_score_class_baselines
        report = run_score_class_baselines(players,matches,audit,args.output,
                                           load_ntrp(args.ntrp_file,players.player_id.tolist()),
                                           load_weather(args.weather_dir,matches.session.unique()),
                                           args.n_iter,args.cv_folds,args.seed,
                                           log_path=None if args.no_log else args.log,
                                           command=' '.join(['python -m utcgnn',*sys.argv[1:]]))
        print(json.dumps({'output':args.output,'tuning':report['tuning'],
                          **{split:{label:row[split] for label,row in report['class_rows'].items()}
                             for split in ('validation','test')}},indent=2))
    elif args.command == 'task3':
        from . import cold_start
        root = cold_start.ROOT
        if args.mode == 'rolling':
            cold_start.rolling(players,matches)
        elif args.mode == 'simulate':
            cold_start.simulate(players,matches,audit,args.draws,args.players_per_draw,args.seed)
        parts = ['# Task 3: cold-start tables\n',
                 'Generated by `python -m utcgnn task3 report` from `artifacts/task3/*/summary.json`. '
                 'Bold: best on that group. "Best is better in": share of session-blocked bootstrap resamples '
                 'in which the bold model beats this row, with the 95% interval of the difference (bold minus this row; '
                 'negative means the bold model is better). Task 1 metric: log loss; Task 2: the score error for both teams, (|E[A games] − A games| + '
                 '|E[B games] − B games|) / 2 (primary; each team\'s error, the winner accuracy and AUC in the last '
                 'section are secondary).\n']
        if (root/'rolling'/'summary.json').exists():
            parts += ['## A. Rolling folds (real new players)\n',
                      cold_start.rolling_tables(json.loads((root/'rolling'/'summary.json').read_text()))+'\n']
        if (root/'simulated'/'summary.json').exists():
            parts += ['## B. Simulated new players (Task 1/2 models, test season)\n',
                      cold_start.simulation_tables(json.loads((root/'simulated'/'summary.json').read_text()))+'\n']
        summaries = [json.loads((root/d/'summary.json').read_text()) if (root/d/'summary.json').exists() else None
                     for d in ('rolling','simulated')]
        parts += ['## Accuracy, AUC and other metrics\n', cold_start.all_metrics_tables(*summaries)]
        Path(args.report).write_text('\n'.join(parts))
        print(f'Wrote {args.report}')
    elif args.command == 'ranking':
        from . import ranking
        plan = list(enumerate(ranking.draws(matches,args.draws,seed=args.seed)))
        if args.mode == 'run':
            for name in args.models:
                for d,chosen in plan:
                    if args.draw is None or args.draw == d:
                        ranking.run_draw(players,matches,name,d,chosen)
        else:
            report = ranking.evaluate(matches,plan,args.models)
            Path(args.report).write_text('# Ranking evaluation tables\n\nGenerated by `python -m utcgnn ranking report` '
                                         'from `artifacts/ranking/summary.json`. Mean ± standard deviation over draws.\n\n'
                                         + ranking.markdown(report) + '\n')
            print(f'Wrote {args.report}')
    elif args.command == 'sample-inputs':
        from .sample_inputs import export_sample
        print(json.dumps(export_sample(players,matches,args.output,args.n,args.split),indent=2))
    elif args.command == 'predict':
        h, model, checkpoint = load_inference_context(
            players, matches, args.checkpoint, args.date, args.include_flagged
        )
        ids = args.team_a+args.team_b
        if len(set(ids)) != 4 or not set(ids) <= set(players.player_id):
            raise ValueError('Supply four distinct registered player IDs')
        p = predict_teams(h, model, checkpoint, [ids])[0]
        print(json.dumps({'team_a_win_probability':p,'date':args.date,
                          'cold_start_players':[player_id for player_id in ids
                                                if h.sets[h.lookup[player_id]]==0]}))
    else:
        groups = load_matchday_groups(args.groups, players.player_id)
        names = load_name_registry(args.names, players.player_id)
        history, model, checkpoint = load_inference_context(
            players, matches, args.checkpoint, args.date, args.include_flagged
        )
        predictions = predict_matchday(
            groups, names, history, model, checkpoint, args.date
        )
        unassigned_ids = unassigned_player_ids(groups, players.player_id)
        unassigned = pd.DataFrame([
            {
                'player_id':player_id,
                'pseudonym':names.loc[player_id].pseudonym,
                'actual_name':names.loc[player_id].original_name,
            }
            for player_id in unassigned_ids
        ])
        output = Path(args.output)
        output.parent.mkdir(parents=True, exist_ok=True)
        predictions.to_csv(output, index=False)
        unassigned_output = Path(args.unassigned_output)
        unassigned_output.parent.mkdir(parents=True, exist_ok=True)
        unassigned.to_csv(unassigned_output, index=False)
        print(json.dumps({
            'output': str(output),
            'courts': groups.court.nunique(),
            'matches': len(predictions),
            'players_scheduled': len(players) - len(unassigned),
            'unassigned_output': str(unassigned_output),
            'unassigned_players': json.loads(unassigned.to_json(orient='records')),
            'predictions': json.loads(predictions.to_json(orient='records')),
        }, indent=2))


if __name__ == '__main__':
    main()
