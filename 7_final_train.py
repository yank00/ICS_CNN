"""
Крок 7. Повне навчання мереж з фронту Парето і тест на SynthSteel-6 та на реальних даних NEU-CLS.

Запуск:  python 7_final_train.py --run 14 --dataset synth
         python 7_final_train.py --run 14 --dataset neu
"""
import argparse

from src import analysis
from src.experiment import final_train

parser = argparse.ArgumentParser()
parser.add_argument("--run", type=int, required=True, help="номер запуску пошуку (run_id)")
parser.add_argument("--dataset", default="synth", choices=["synth", "neu"])
parser.add_argument("--epochs", type=int, default=40)
parser.add_argument("--seeds", default="0,1,2")
args = parser.parse_args()

final_train(args.run, args.dataset, args.epochs, [int(s) for s in args.seeds.split(",")])
results = analysis.final_results(args.run)
print(results[results.dataset_id == args.dataset].drop(columns="arch_key").round(4).to_string(index=False))
