"""Rebuild the shared results, or optionally retrain one tabular analysis."""
import argparse
import sys
from pathlib import Path

ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT/'analysis'))

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--refit',metavar='ANALYSIS_ID',help='Retrain a listed analysis, for example A0123.')
    parser.add_argument('--model',choices=['all','linear','svm','extra_trees','xgboost','catboost'],default='all')
    parser.add_argument('--one-fold',action='store_true',help='Check one test fold only; not a full result.')
    parser.add_argument('--list',action='store_true',help='List analyses that can be retrained from the shared data.')
    parser.add_argument('--non-speech',action='store_true',help='With --list, show only task/demographic analyses.')
    parser.add_argument('--output',type=Path,default=ROOT/'results')
    args=parser.parse_args()
    if args.non_speech and not args.list:
        parser.error('--non-speech is a filter for --list.')
    if args.refit or args.list:
        from reproduce import refit
        refit(ROOT,args)
    else:
        from reproduce import report
        report(ROOT,args.output.resolve())
