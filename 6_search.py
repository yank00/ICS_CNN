"""
Крок 6. Пошук архітектури алгоритмом ICS та порівняння з класичним CS і випадковим пошуком.

Один запуск ICS:                    python 6_search.py --algorithm ICS --budget 60
Порівняння (3 алгоритми x 5 seed):  python 6_search.py --compare --seeds 5      (~7-8 год на CPU)
"""
import argparse
import time

from src import analysis
from src.experiment import run_search

parser = argparse.ArgumentParser()
parser.add_argument("--algorithm", default="ICS", choices=["ICS", "CS", "Random"])
parser.add_argument("--budget", type=int, default=60, help="скільки мереж навчити за один запуск")
parser.add_argument("--pop", type=int, default=10, help="кількість гнізд")
parser.add_argument("--epochs", type=int, default=8, help="епох навчання одного кандидата")
parser.add_argument("--seed", type=int, default=0)
parser.add_argument("--objectives", default="error,macs", help="через кому: error, params, macs, latency_ms")
parser.add_argument("--compare", action="store_true", help="запустити ICS, CS і Random з різними seed")
parser.add_argument("--seeds", type=int, default=5)
args = parser.parse_args()
objectives = args.objectives.split(",")

if not args.compare:
    run_id = run_search(args.algorithm, objectives, args.budget, args.pop, args.seed, args.epochs)
    print(f"\nЗапуск {run_id} завершено. Фронт Парето:")
    print(analysis.pareto_front(run_id).drop(columns="arch_key").to_string(index=False))
else:
    experiment = time.strftime("compare_%Y%m%d_%H%M%S")
    for seed in range(args.seeds):
        for algorithm in ["ICS", "CS", "Random"]:
            print(f"\n######## {algorithm}, seed {seed}")
            run_search(algorithm, objectives, args.budget, args.pop, seed, args.epochs, experiment=experiment)

    print(f"\nЕксперимент {experiment}")
    print(analysis.compare_table(experiment).to_string(index=False))
    print(analysis.search_behaviour(experiment).to_string(index=False))
    analysis.plot_convergence(experiment).savefig(f"results/{experiment}_convergence.png", dpi=150)
