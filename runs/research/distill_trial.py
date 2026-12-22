"""Distillation trial: does a width-8 student taught by teachers beat the same student alone?

One job per (dataset, seed): 4 width-32 teachers (the ensemble trial's settings), then 4 students
of width 8 with the same epochs: alone, taught by teacher 1, taught by all 4, and taught by all 4
without mixed rows. Test scores; every network picks its epoch on validation.
Run from the repository root: python runs/research/distill_trial.py > runs/research/distill.jsonl
"""
import json
import sys
import time
from functools import partial
from multiprocessing import Pool

sys.path.insert(0, ".")
from examples.datasets import load_adult, load_bike_sharing, load_covertype
from examples.distill import DistilledNet, ensemble_scores, train_student
from puregrad import DeepTabularNet, evaluate, train

LOAD = {"adult": partial(load_adult, max_rows=12000), "bike": load_bike_sharing,
        "covertype": partial(load_covertype, max_rows=30000)}
FIT = {"batch_size": 128, "verbose": False}


def job(task):
    name, seed = task
    data = LOAD[name]()
    key = "accuracy" if data.class_names else "rmse"
    config = {"n_numeric": len(data.train.numeric[0]), "cat_cardinalities": data.cardinalities,
              "n_classes": len(data.class_names) if data.class_names else None, "depth": 2,
              "target_scale": data.target_scale}
    score = lambda net: round(evaluate(net, data.test)[key], 4)
    result, clock = {"data": name, "seed": seed}, time.perf_counter()

    teachers = []
    for i in range(4):
        teacher = DeepTabularNet(**config, width=32, seed=100 * seed + i)
        train(teacher, data.train, data.val, epochs=8, seed=100 * seed + i, **FIT)
        teachers.append(teacher)
    result["teacher_" + key] = [score(t) for t in teachers]
    result["ensemble_" + key] = round(ensemble_scores(teachers, data.test)[key], 4)
    result["teacher_seconds"] = round(time.perf_counter() - clock)

    alone = DeepTabularNet(**config, width=8, seed=seed)
    clock = time.perf_counter()
    train(alone, data.train, data.val, epochs=16, seed=seed, **FIT)
    result["alone"], result["alone_seconds"] = score(alone), round(time.perf_counter() - clock)
    for arm, members, extra in (("one_teacher", teachers[:1], 1.0),
                                ("four_teachers", teachers, 1.0),
                                ("four_no_mixed_rows", teachers, 0.0)):
        net, clock = DistilledNet(**config, width=8, seed=seed), time.perf_counter()
        train_student(members, data, net, extra_rows=extra, seed=seed, epochs=16, **FIT)
        result[arm], result[arm + "_seconds"] = score(net), round(time.perf_counter() - clock)
    return result


if __name__ == "__main__":
    tasks = [(name, seed) for seed in (1, 2, 3) for name in ("adult", "bike", "covertype")]
    with Pool(3) as pool:  # other heavy jobs share this machine
        for result in pool.imap_unordered(job, tasks):
            print(json.dumps(result), flush=True)
