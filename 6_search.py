"""
Крок 6. Пошук архітектури і порівняння алгоритмів в однаковому просторі та за однаковий бюджет навчань.

Алгоритми: ICS, класичний CS, Random, Random-MACs (стратифікований за MACs), NSGA-II;
абляції ICS: ICS-noOBL (без OBL-ініціалізації), ICS-noRepair (без ремонту кандидатів).
Основна метрика (зафіксована наперед): площа під кривою гіпероб'єму (AUC HV) за весь бюджет;
порівняння - парні повтори (однаковий seed) і однобічний критерій Вілкоксона.

Один запуск ICS:   python 6_search.py --algorithm ICS --budget 60
Порівняння:        python 6_search.py --compare --seeds 6 --workers 6 --threads 2
Продовжити після зупинки:  та сама команда з --experiment <назва з першого запуску>
"""
import argparse
import os
import time

from src import analysis
from src.cuckoo import ABLATIONS, ALGORITHMS, MAIN_ALGORITHMS
from src.experiment import run_compare, run_search


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--algorithm", default="ICS", choices=list(ALGORITHMS))
    parser.add_argument("--budget", type=int, default=60, help="скільки мереж навчити за один запуск")
    parser.add_argument("--pop", type=int, default=10, help="розмір популяції")
    parser.add_argument("--epochs", type=int, default=8, help="епох навчання одного кандидата")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--compare", action="store_true", help="усі алгоритми й абляції з різними seed")
    parser.add_argument("--seeds", type=int, default=6, help="кількість парних повторів")
    parser.add_argument("--workers", type=int, default=1, help="скільки запусків виконувати паралельно")
    parser.add_argument("--threads", type=int, default=2, help="потоків PyTorch на один процес")
    parser.add_argument("--experiment", default=None, help="назва експерименту (щоб продовжити перерваний)")
    args = parser.parse_args()
    search = dict(budget=args.budget, pop_size=args.pop, epochs=args.epochs)

    if not args.compare:
        run_id = run_search(args.algorithm, seed=args.seed, **search)
        print(f"\nЗапуск {run_id} завершено. Фронт Парето:")
        print(analysis.pareto_front(run_id).drop(columns="arch_key").to_string(index=False))
        return

    experiment = args.experiment or time.strftime("compare_%Y%m%d_%H%M%S")
    start = time.time()
    run_compare(experiment, MAIN_ALGORITHMS + ABLATIONS, range(args.seeds), args.workers, args.threads, **search)
    print(f"\nЕксперимент {experiment} ({(time.time() - start) / 3600:.1f} год)")
    os.makedirs("results", exist_ok=True)
    table = analysis.compare_table(experiment)
    table.to_csv(f"results/{experiment}_compare.csv", index=False, encoding="utf-8-sig")
    print(table.to_string(index=False))
    analysis.plot_convergence(experiment).savefig(f"results/{experiment}_convergence.png", dpi=150)
    analysis.plot_convergence(experiment, ["ICS"] + ABLATIONS, "Абляції ICS") \
        .savefig(f"results/{experiment}_ablation.png", dpi=150)
    print(f"\nДалі: python 7_final_train.py --experiment {experiment}")


if __name__ == "__main__":
    main()
