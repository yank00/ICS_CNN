"""
Крок 7. Фінальне навчання і вибір моделей за validation.

1. Для кожного методу пошуку - однакова кількість фіналістів за правилом, зафіксованим наперед
   (src/experiment.py: MACS_LIMIT, PARAMS_LIMIT, N_FINALISTS); плюс базові DS-CNN і MobileNetV3-Small.
2. Кожна модель навчається повністю з 3 seed на SynthSteel-6 і, з нуля, на NEU-CLS.
3. Архітектура і чекпойнт вибираються лише за validation.
4. Фінальні метрики вибраних моделей - на новій відкладеній вибірці (SynthSteel-6) і на тесті NEU-CLS.
5. Для вибраних моделей - вимір розгортання: INT8-розмір файлу, пам'ять, затримка, зміна точності.

Запуск:  python 7_final_train.py --experiment compare_... --workers 4 --threads 2
"""
import argparse

import pandas as pd

from src import analysis
from src.experiment import deploy_report, final_train


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--experiment", required=True, help="назва експерименту з кроку 6")
    parser.add_argument("--datasets", default="synth,neu")
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--epochs", type=int, default=40, help="лише для швидкої перевірки; у роботі - 40")
    parser.add_argument("--seeds", default="0,1,2")
    args = parser.parse_args()
    datasets = args.datasets.split(",")
    pd.set_option("display.width", 200)

    final_train(args.experiment, datasets, args.workers, args.threads, args.epochs,
                [int(s) for s in args.seeds.split(",")])
    print("\nВимір розгортання (в одному потоці, без інших процесів):")
    deploy_report(args.experiment, "synth")

    for d, cls in [("synth", "crack"), ("neu", "crazing")]:
        if d in datasets:
            t = analysis.final_table(args.experiment, d, cls)
            t.to_csv(f"results/{args.experiment}_final_{d}.csv", index=False, encoding="utf-8-sig")
            print(f"\n{d}: моделі, вибрані за validation")
            print(t.to_string(index=False))
    t = analysis.deploy_table(args.experiment)
    t.to_csv(f"results/{args.experiment}_deploy.csv", index=False, encoding="utf-8-sig")
    print(t.drop(columns=["experiment", "device_info"]).to_string(index=False))


if __name__ == "__main__":
    main()
