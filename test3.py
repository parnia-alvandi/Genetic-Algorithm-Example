"""
EX03 - Genetic Algorithm for Feature Selection (Diabetes Dataset)
- Gene Representation  : Binary (1=selected, 0=not selected)
- Fitness Function     : Neural Network accuracy (best arch from EX02)
- Selection            : Rank-Based Selection
- Crossover            : Two-Point Crossover
- Mutation             : Adaptive Bit-Flip Mutation
"""

import random, os, warnings
import numpy as np
import pandas as pd
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.neural_network import MLPClassifier
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.metrics import confusion_matrix

warnings.filterwarnings("ignore")
random.seed(42)
np.random.seed(42)

# ── 1. Load Dataset ──────────────────────────────────────────────────────────

def load_dataset():
    for path in ["early_stage_diabetes.csv", "EX02/early_stage_diabetes.csv"]:
        if os.path.exists(path):
            df = pd.read_csv(path)
            for col in df.columns:
                if df[col].dtype == object or str(df[col].dtype) in ("str","string"):
                    df[col] = LabelEncoder().fit_transform(df[col].astype(str))
            X = df.drop("Class", axis=1).values
            y = df["Class"].values
            features = list(df.drop("Class", axis=1).columns)
            print(f"Dataset: {X.shape[0]} samples, {X.shape[1]} features")
            return X, y, features
    raise FileNotFoundError("early_stage_diabetes.csv not found")

# ── 2. Find Best NN Architecture (EX02 method) ───────────────────────────────

def find_best_arch(X, y, scaler):
    X_sc = scaler.transform(X)
    Xtr, Xte, Ytr, Yte = train_test_split(X_sc, y, train_size=0.8, random_state=30, stratify=y)
    best_acc, best_arch = -1, None
    for i in [5, 10, 15, 20, 25]:
        for j in [6, 12, 24, 30, 36]:
            m = MLPClassifier(hidden_layer_sizes=(i,j), activation='relu', solver='adam',
                              alpha=0.001, max_iter=500, random_state=42)
            m.fit(Xtr, Ytr)
            acc = m.score(Xte, Yte)
            if acc > best_acc:
                best_acc, best_arch = acc, (i, j)
    print(f"Best NN arch (EX02): {best_arch}  |  Test Acc: {best_acc:.4f}")
    return best_arch

# ── 3. Fitness Function ───────────────────────────────────────────────────────

def fitness(chrom, X, y, scaler, arch):
    idx = [i for i, b in enumerate(chrom) if b]
    if not idx:
        return 0.0
    X_sel = scaler.transform(X)[:, idx]
    model = MLPClassifier(hidden_layer_sizes=arch, activation='relu', solver='adam',
                          alpha=0.001, max_iter=500, random_state=42,
                          early_stopping=True, n_iter_no_change=15)
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    return cross_val_score(model, X_sel, y, cv=cv, scoring='accuracy').mean()

# ── 4. GA Operators ───────────────────────────────────────────────────────────

def init_pop(pop_size, n):
    pop = []
    while len(pop) < pop_size:
        c = [random.randint(0,1) for _ in range(n)]
        if sum(c): pop.append(c)
    return pop

def rank_select(pop, fits):
    n = len(pop)
    ranks = np.zeros(n)
    for r, i in enumerate(np.argsort(fits)):
        ranks[i] = r + 1
    probs = ranks / ranks.sum()
    return pop[np.random.choice(n, p=probs)][:]

def two_point_crossover(p1, p2, rate=0.85):
    if random.random() < rate:
        n = len(p1)
        a, b = sorted(random.sample(range(1, n), 2))
        c1 = p1[:a] + p2[a:b] + p1[b:]
        c2 = p2[:a] + p1[a:b] + p2[b:]
        for c in (c1, c2):
            if not sum(c): c[random.randint(0, n-1)] = 1
        return c1, c2
    return p1[:], p2[:]

def mutate(chrom, rate=0.08, gen=0, max_gen=10):
    r = rate * (1 - 0.75 * gen / max(max_gen, 1))
    m = [1-b if random.random() < r else b for b in chrom]
    if not sum(m): m[random.randint(0, len(m)-1)] = 1
    return m

# ── 5. Genetic Algorithm ──────────────────────────────────────────────────────

def genetic_algorithm(X, y, features, arch, pop_size=30, generations=10, elite=2):
    n = X.shape[1]
    scaler = StandardScaler().fit(X)

    print(f"\n{'='*60}")
    print(f"  GA | pop={pop_size} | gen={generations} | arch={arch}")
    print(f"  Selection: Rank-Based | Crossover: Two-Point | Mutation: Adaptive Bit-Flip")
    print(f"{'='*60}")

    pop = init_pop(pop_size, n)
    best_chrom, best_fit = None, -1

    for g in range(generations):
        fits = [fitness(c, X, y, scaler, arch) for c in pop]
        bi = int(np.argmax(fits))
        if fits[bi] > best_fit:
            best_fit, best_chrom = fits[bi], pop[bi][:]

        sel = [features[i] for i, b in enumerate(pop[bi]) if b]
        print(f"Gen {g+1:02d}/{generations} | Acc: {fits[bi]:.4f} | Features ({sum(pop[bi])}/{n}): {sel}")

        # next generation
        elites = [pop[i][:] for i in np.argsort(fits)[-elite:]]
        new_pop = elites[:]
        while len(new_pop) < pop_size:
            c1, c2 = two_point_crossover(rank_select(pop, fits), rank_select(pop, fits))
            new_pop += [mutate(c1, gen=g, max_gen=generations),
                        mutate(c2, gen=g, max_gen=generations)]
        pop = new_pop[:pop_size]

    return best_chrom, best_fit, scaler

# ── 6. Final Report ───────────────────────────────────────────────────────────

def report(chrom, features, X, y, arch, scaler):
    sel_idx = [i for i, b in enumerate(chrom) if b]
    sel_names = [features[i] for i in sel_idx]
    rem_names = [features[i] for i, b in enumerate(chrom) if not b]

    X_sc = scaler.transform(X)
    def eval_model(X_in):
        Xtr, Xte, Ytr, Yte = train_test_split(X_in, y, train_size=0.8, random_state=30, stratify=y)
        m = MLPClassifier(hidden_layer_sizes=arch, activation='relu', solver='adam',
                          alpha=0.001, max_iter=500, random_state=42)
        m.fit(Xtr, Ytr)
        return m.score(Xte, Yte), m.predict(Xte), Yte

    acc_sel, ypred, yte = eval_model(X_sc[:, sel_idx])
    acc_all, _, _       = eval_model(X_sc)

    print(f"\n{'='*60}")
    print("  RESULTS")
    print(f"{'='*60}")
    print(f"  Chromosome : {chrom}")
    print(f"  Selected ({len(sel_names)}): {sel_names}")
    print(f"  Removed  ({len(rem_names)}): {rem_names}")
    print(f"\n  Accuracy (GA features) : {acc_sel:.4f} ({acc_sel*100:.1f}%)")
    print(f"  Accuracy (all {len(features)} features) : {acc_all:.4f} ({acc_all*100:.1f}%)")
    print(f"\n  Confusion Matrix:\n{confusion_matrix(yte, ypred)}")
    
    print(f"\nBest Fitness : {best_fit:.4f}")

    print(f"\n  {'Feature':<25} {'Selected'}")
    print(f"  {'-'*40}")
    for i, name in enumerate(features):
        print(f"  {name:<25} {'✓' if chrom[i] else '✗'}")

# ── Main ──────────────────────────────────────────────────────────────────────

X, y, features = load_dataset()
scaler_tmp = StandardScaler().fit(X)
arch = find_best_arch(X, y, scaler_tmp)

best_chrom, best_fit, scaler = genetic_algorithm(
    X, y, features, arch,
    pop_size=30, generations=10, elite=2
)

report(best_chrom, features, X, y, arch, scaler)