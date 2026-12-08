import argparse
import json
from pathlib import Path

def main():
    p = argparse.ArgumentParser(description='Avito CTR: PLE, content encoder, history attention and iALS')
    sub = p.add_subparsers(dest='command', required=True)
    a = sub.add_parser('prepare')
    a.add_argument('--data-dir', type=Path, required=True)
    a.add_argument('--cache', type=Path, required=True)
    a.add_argument('--checkpoint', type=Path)
    a = sub.add_parser('predict')
    a.add_argument('--data-dir', type=Path, required=True)
    a.add_argument('--cache', type=Path, required=True)
    a.add_argument('--checkpoint', type=Path, required=True)
    a.add_argument('--split', choices=['val', 'test'], required=True)
    a.add_argument('--output', type=Path, required=True)
    a.add_argument('--threads', type=int, default=4)
    a.add_argument('--batch-size', type=int, default=1024)
    a = sub.add_parser('evaluate')
    a.add_argument('--predictions', type=Path, required=True)
    a.add_argument('--labels', dest='labels_path', type=Path, required=True)
    a.add_argument('--output', type=Path, required=True)
    a = sub.add_parser('train')
    a.add_argument('--cache', type=Path, required=True)
    a.add_argument('--data-dir', type=Path, required=True)
    a.add_argument('--output', type=Path, required=True)
    a.add_argument('--config', type=Path, required=True)
    a.add_argument('--smoke', action='store_true')
    a.add_argument('--base-checkpoint', type=Path, help='Optional frozen PLE checkpoint from a prior train run')
    a = sub.add_parser('train-lgbm')
    a.add_argument('--cache', type=Path, required=True)
    a.add_argument('--data-dir', type=Path, required=True)
    a.add_argument('--output', type=Path, required=True)
    args = vars(p.parse_args())
    command = args.pop('command')
    if command == 'prepare':
        from .prepare import prepare
        result = prepare(**args)
    elif command == 'predict':
        from .inference import predict
        result = predict(**args)
    elif command == 'evaluate':
        from .inference import evaluate
        result = evaluate(**args)
    elif command == 'train':
        from .training import train
        result = train(**args)
    else:
        from .baseline import train_lgbm
        result = train_lgbm(**args)
    print(json.dumps(result, ensure_ascii=False, indent=2))
if __name__ == '__main__':
    main()
