

# needed libraries
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


# dataset paths
data_dir="data"
# individual paths
BX_BOOK_RATINGS_PATH = "BX-Book-Ratings.csv"
BX_BOOKS_RATINGS_PATH = "BX-Books.csv"
BX_USERS_PATH = "BX-Users.csv"


# global seed (makes the program reproducible)
GLOBAL_SEED = 0


# the percentage to split the data into train and test
# e.g., 0.2 test and 0.8 train
TRAIN_DATA_PERC = 0.8
TEST_DATA_PERC = 1 - TRAIN_DATA_PERC


# class used for handling the data itself
# e.g., filtering, cleaning, etc
class BookData:

  # initializing
  def __init__(self):
    # dataset fully loaded
    self.ratings_full = None
    self.books_full = None
    self.users_full = None
    # explicit ratings (ignore implicit zero scores)
    self.explicit_ratings_full = None
    # rating test and train
    self.explicit_train_ratings = None
    self.explicit_test_ratings = None

  # load the datas
  def load(self):
    # users rating books info : 
    # User-ID, ISBN (unique global book id), Book-Rating
    fs = f"{data_dir}/{BX_BOOK_RATINGS_PATH}"
    print(f'[IO] reading file {fs}')
    self.ratings_full = pd.read_csv (
        fs,
        sep=";",
        # string quotes
        quotechar='"',
        encoding="latin-1",
        dtype = {
          "User-ID": "int32",
          "ISBN": "str",
          "Book-Rating": "int8"
        },
        # skip malformed lines,
        # e.g., has 9 columns instead of 8
        on_bad_lines="skip"
    )
    # books columns :
    # ISBN, title, publication year and name, urls, etc
    fs = f"{data_dir}/{BX_BOOKS_RATINGS_PATH}"
    print(f'[IO] reading file {fs}')
    self.books_full = pd.read_csv (
        fs,
        sep=";",
        quotechar='"',
        encoding="latin-1",
        dtype = {
          "ISBN": "str",
          "Year-Of-Publication": "str"
        },
        # load it fully into memory
        low_memory=False,
        on_bad_lines="skip"
    )
    # users info :
    # User-Id, location, age
    # age can be null
    fs = f"{data_dir}/{BX_USERS_PATH}"
    print(f'[IO] reading file {fs}')
    self.users_full = pd.read_csv (
        fs,
        sep=";",
        quotechar='"',
        encoding="latin-1",
        dtype = {
          "User-ID": "int32",
          "Age": "float32"
        },
        na_values=["NULL"],
        on_bad_lines="skip"
    )

  # print a portion of the full datasets
  def print_full(self):
      print()
      print(f'book ratings table : \n\n', self.ratings_full, '\n')
      print(f'book books table : \n\n', self.books_full, '\n')
      print(f'book users table : \n\n', self.users_full, '\n')

  # show info to check and see how many users and books
  # are suitable for training
  def inspect(self):
      r = self.ratings_full
      print("ratings shape : ", r.shape)
      print("zero-rating share : ", (r["Book-Rating"] == 0).mean())
      # check how many users and books have more than "i" ratings
      # this shows of them are actually active and suitable
      # for increasing the density of the matrix
      for i in [5, 10, 15]:
        print()
        print(f"users with >={i} ratings :", (r.groupby("User-ID").size() >= i).sum())
        print(f"books with >={i} ratings :", (r.groupby("ISBN").size() >= i).sum())

  # zero does not mean the user did not like the book
  # it means the user didn't explicity rate the book at all
  def get_explicit_ratings(self):
    # only find the indices of the ratings higher than zero
    inds = self.ratings_full["Book-Rating"] > 0
    # copy them to a new data frame (table)
    self.explicit_ratings_full = self.ratings_full[inds].copy()

  # split the ratings into train and test
  def split_explicit_rating_train_and_test(self, test_frac=TEST_DATA_PERC):
    rng = np.random.default_rng(GLOBAL_SEED)
    rs = self.explicit_ratings_full
    idx = rng.permutation(len(rs))
    cut = int(len(rs) * (1 - test_frac))
    self.explicit_train_ratings = rs.iloc[idx[:cut]].copy()
    self.explicit_test_ratings  = rs.iloc[idx[cut:]].copy()
    tra = self.explicit_train_ratings
    trb = self.explicit_test_ratings
    print(f"explicit train rows: {len(tra)}, test rows: {len(trb)}")


# the baseline model : the custom model should not do worst
# if it does, the custom model is not only bad, it's broken
class BaselineModel:

  def __init__(self, db=None):
    self.global_mean = 0.0
    self.db = db
    self.book_stats = None
    self.recommendable = None
    self._lookup = {}

  # calculate the global mean needed for the baseline
  def calc_global_mean(self):
    # calculate the mean of the book scores (ratings)
    self.global_mean = float (
      self.db.explicit_train_ratings["Book-Rating"].mean()
    )

  # calculate the count, mean, sum of the ratings
  def calc_book_stats(self):
    rs = self.db.explicit_train_ratings
    # calculate count, mean, sum at once
    self.book_stats = rs.groupby("ISBN")["Book-Rating"].agg (
      count="size", sum="sum", mean="mean"
    )

  # keep only books with enough ratings, and compute the smoothed mean
  def calc_bayes_scores(self, min_count=10):
      bs = self.book_stats
      m, C = min_count, self.global_mean
      # shrink low-count books toward the global mean
      bs["bayes"] = (bs["sum"] + m * C) / (bs["count"] + m)
      # keep only books with enough evidence
      self.recommendable = bs[bs["count"] >= m].sort_values("bayes", ascending=False)
      self._lookup = self.recommendable["bayes"].to_dict()
      print(f"recommendable books (>= {min_count} ratings): {len(self.recommendable)}")
  
  # predict a rating for any book (used for RMSE)
  def predict(self, isbn):
      if self.recommendable is None:
          return self.global_mean
      # .get on a Series of a MultiIndex won't work — use a dict lookup
      return self._lookup.get(isbn, self.global_mean)

  def evaluate(self):
    test = self.db.explicit_test_ratings
    preds = test["ISBN"].map(self._lookup).fillna(self.global_mean)
    err = test["Book-Rating"] - preds
    rmse = float((err ** 2).mean() ** 0.5)
    mae  = float(err.abs().mean())
    print(f"Baseline  RMSE = {rmse:.4f}   MAE = {mae:.4f}")
    return rmse, mae


# this model should be better than the baseline
class CustomModel:
    """
    Item-based kNN collaborative filtering.

    Pipeline:
      prepare()  -> hard-filter, build user-item matrix, compute item-item cosine similarity
      predict()  -> weighted average of user's ratings on k most similar books
      sweep_k()  -> loop k=1..15, record train/test RMSE, precision@K, recall@K,
                    coverage, popularity
      evaluate() -> baselines + confusion matrix on best k
    """

    def __init__(self, db=None,
                 min_users=20, min_ratings=10,
                 positive_thresh=7, eval_k=10):
        self.db = db
        self.min_users = min_users
        self.min_ratings = min_ratings
        self.positive_thresh = positive_thresh
        self.eval_k = eval_k

        # filled by prepare()
        self.train_df = None
        self.test_df = None
        # (n_users x n_books) dense float32 matrix
        self.M = None
        self.user_ids = None
        self.book_isbns = None
        self.user_to_pos = None
        self.isbn_to_pos = None
        # (n_books x n_books) item-item cosine
        self.sim = None

        # baselines
        self.global_mean = 0.0
        self.item_mean = None

        # filled by sweep_k()
        self.best_k = None
        self.sweep_results = None

    # STEP 1 — filter, split, build matrix, compute similarity
    def prepare(self):
        rs = self.db.explicit_ratings_full

        # keep only users and books with enough evidence
        user_counts = rs["User-ID"].value_counts()
        book_counts = rs["ISBN"].value_counts()
        active_users  = user_counts[user_counts  >= self.min_users].index
        popular_books = book_counts[book_counts  >= self.min_ratings].index
        rs = rs[rs["User-ID"].isin(active_users) & rs["ISBN"].isin(popular_books)]
        rs = rs.drop_duplicates(subset=["User-ID", "ISBN"]).reset_index(drop=True)

        print(f"[CF] after filter: {len(rs)} ratings, "
              f"{rs['User-ID'].nunique()} users, {rs['ISBN'].nunique()} books")
        print(f"[CF] thresholds: users >= {self.min_users}, books >= {self.min_ratings}")

        # split
        rng = np.random.default_rng(0)
        idx = rng.permutation(len(rs))
        n_test = int(len(rs) * 0.20)
        self.test_df  = rs.iloc[idx[:n_test]].reset_index(drop=True)
        self.train_df = rs.iloc[idx[n_test:]].reset_index(drop=True)
        print(f"[CF] train: {len(self.train_df)}  test: {len(self.test_df)}")

        # user-item matrix from TRAIN only
        user_item = self.train_df.pivot_table(
            index="User-ID", columns="ISBN", values="Book-Rating"
        ).fillna(0)

        self.user_ids  = user_item.index.to_numpy()
        self.book_isbns = user_item.columns.to_numpy()
        self.M = user_item.to_numpy(dtype=np.float32)
        self.user_to_pos = {u: i for i, u in enumerate(self.user_ids)}
        self.isbn_to_pos = {b: i for i, b in enumerate(self.book_isbns)}

        # item-item cosine similarity
        self.sim = self._cosine_sim(self.M.T)
        min_neighbors = int((self.sim > 0).sum(axis=1).min())
        print(f"[CF] matrix: {self.M.shape}  "
              f"min #neighbors>0: {min_neighbors}")

        # baselines
        self.global_mean = float(self.M[self.M > 0].mean())
        counts = (self.M > 0).sum(axis=0)
        sums   = self.M.sum(axis=0)
        self.item_mean = np.divide(
            sums, counts,
            out=np.full(len(self.book_isbns), self.global_mean, dtype=np.float32),
            where=counts > 0,
        )
        print(f"[CF] global mean: {self.global_mean:.3f}")

    # STEP 2 — hand-rolled cosine similarity, vectorized
    @staticmethod
    def _cosine_sim(A):
        """Rows of A are vectors; returns (n x n) cosine similarity, diag = 0."""
        norms = np.linalg.norm(A, axis=1, keepdims=True)
        norms[norms == 0] = 1e-12
        An = A / norms
        S = An @ An.T
        np.fill_diagonal(S, 0.0)
        return S

    # STEP 3 — predict a single rating
    def predict(self, user_pos, book_pos, k):
        rated = np.where(self.M[user_pos] > 0)[0]
        if len(rated) == 0:
            return self.global_mean
        sims = self.sim[book_pos, rated]
        if sims.max() <= 0:
            return self.global_mean
        top = np.argsort(-sims)[:k]
        w = sims[top]
        if w.sum() == 0:
            return self.global_mean
        return float(np.dot(w, self.M[user_pos, rated[top]]) / w.sum())

    # STEP 4 — k sweep: RMSE + precision/recall + coverage/popularity
    def sweep_k(self, k_values=range(1, 16)):
        rows = []
        train_sample = self.train_df.sample(
            min(3000, len(self.train_df)), random_state=42
        )

        print(f"\n[CF] k sweep  (prec/rec @{self.eval_k}, "
              f"positive >= {self.positive_thresh})")
        print(f"{'k':>3} | {'trainRMSE':>9} | {'testRMSE':>8} | "
              f"{'prec':>5} | {'rec':>5} | {'cov':>5} | {'avgPop':>6}")
        print("-" * 62)

        for k in k_values:
            tr = self._rmse(train_sample, k)
            te = self._rmse(self.test_df,  k)
            pr, rc = self._precision_recall(k)
            cov, pop = self._coverage_popularity(k)
            rows.append(dict(k=k, train_rmse=tr, test_rmse=te,
                             precision=pr, recall=rc,
                             coverage=cov, avg_pop=pop))
            print(f"{k:>3} | {tr:>9.3f} | {te:>8.3f} | "
                  f"{pr:>5.3f} | {rc:>5.3f} | {cov:>5.2f} | {pop:>6.1f}")

        self.sweep_results = pd.DataFrame(rows)
        self.best_k = int(self.sweep_results.loc[
            self.sweep_results["test_rmse"].idxmin(), "k"
        ])
        print(f"\n[CF] best k = {self.best_k}")
        return self.sweep_results

    def _rmse(self, df, k):
        errs = []
        for u_id, isbn, actual in df[["User-ID", "ISBN", "Book-Rating"]].itertuples(
            index=False, name=None
        ):
            u = self.user_to_pos.get(u_id)
            b = self.isbn_to_pos.get(isbn)
            if u is None or b is None:
                continue
            errs.append((self.predict(u, b, k) - float(actual)) ** 2)
        return float(np.sqrt(np.mean(errs))) if errs else float("nan")

    def _precision_recall(self, k):
        precs, recs = [], []
        for uid, g in self.test_df.groupby("User-ID"):
            u = self.user_to_pos.get(uid)
            if u is None:
                continue
            positives = set(g.loc[g["Book-Rating"] >= self.positive_thresh, "ISBN"])
            candidates = [(isbn, self.isbn_to_pos[isbn])
                          for isbn in g["ISBN"] if isbn in self.isbn_to_pos]
            if not positives or not candidates:
                continue
            scores = np.array([self.predict(u, b, k) for _, b in candidates])
            top = np.argsort(-scores)[:self.eval_k]
            top_isbns = {candidates[i][0] for i in top}
            hits = len(top_isbns & positives)
            precs.append(hits / self.eval_k)
            recs.append(hits / len(positives))
        if not precs:
            return float("nan"), float("nan")
        return float(np.mean(precs)), float(np.mean(recs))

    def _coverage_popularity(self, k):
        recs = []
        for uid, isbn in self.test_df[["User-ID", "ISBN"]].itertuples(
            index=False, name=None
        ):
            u = self.user_to_pos.get(uid)
            b = self.isbn_to_pos.get(isbn)
            if u is None or b is None:
                continue
            rated = np.where(self.M[u] > 0)[0]
            if len(rated) == 0:
                continue
            top = np.argsort(-self.sim[b, rated])[:k]
            recs.extend(rated[top].tolist())
        if not recs:
            return 0.0, 0.0
        coverage = len(set(recs)) / len(self.book_isbns)
        pop = float(np.mean([int((self.M[:, b] > 0).sum()) for b in recs]))
        return coverage, pop

    # STEP 5 — baselines + confusion matrix at best k
    def evaluate(self):
        assert self.best_k is not None, "call sweep_k() first"

        # baselines on the SAME test set
        global_rmse = self._rmse_baseline(lambda u, b: self.global_mean)
        item_rmse   = self._rmse_baseline(lambda u, b: float(self.item_mean[b]))
        knn_rmse    = self._rmse(self.test_df, self.best_k)

        print(f"\n[CF] === baseline comparison (test RMSE, k={self.best_k}) ===")
        print(f"  global-mean baseline : {global_rmse:.3f}")
        print(f"  item-mean baseline   : {item_rmse:.3f}")
        print(f"  kNN                  : {knn_rmse:.3f}")

        # confusion matrix at positive_thresh
        y_true, y_pred = [], []
        for u_id, isbn, actual in self.test_df[
            ["User-ID", "ISBN", "Book-Rating"]
        ].itertuples(index=False, name=None):
            u = self.user_to_pos.get(u_id)
            b = self.isbn_to_pos.get(isbn)
            if u is None or b is None:
                continue
            pred = self.predict(u, b, self.best_k)
            y_true.append(1 if float(actual) >= self.positive_thresh else 0)
            y_pred.append(1 if pred >= self.positive_thresh else 0)

        y_true = np.array(y_true, dtype=np.int8)
        y_pred = np.array(y_pred, dtype=np.int8)
        tp = int(((y_true == 1) & (y_pred == 1)).sum())
        tn = int(((y_true == 0) & (y_pred == 0)).sum())
        fp = int(((y_true == 0) & (y_pred == 1)).sum())
        fn = int(((y_true == 1) & (y_pred == 0)).sum())

        accuracy  = (tp + tn) / max(1, tp + tn + fp + fn)
        precision = tp / max(1, tp + fp)
        recall    = tp / max(1, tp + fn)
        f1        = 2 * precision * recall / max(1e-12, precision + recall)

        print(f"\n[CF] === confusion matrix (positive >= {self.positive_thresh}) ===")
        print(f"                 pred=0     pred=1")
        print(f"  actual=0  {tn:>10} {fp:>10}")
        print(f"  actual=1  {fn:>10} {tp:>10}")
        print(f"  accuracy={accuracy:.3f}  precision={precision:.3f}  "
              f"recall={recall:.3f}  f1={f1:.3f}")

        return dict(global_rmse=global_rmse, item_rmse=item_rmse,
                    knn_rmse=knn_rmse, best_k=self.best_k,
                    tp=tp, tn=tn, fp=fp, fn=fn,
                    accuracy=accuracy, precision=precision,
                    recall=recall, f1=f1)

    def _rmse_baseline(self, predictor):
        errs = []
        for u_id, isbn, actual in self.test_df[
            ["User-ID", "ISBN", "Book-Rating"]
        ].itertuples(index=False, name=None):
            u = self.user_to_pos.get(u_id)
            b = self.isbn_to_pos.get(isbn)
            if u is None or b is None:
                continue
            errs.append((predictor(u, b) - float(actual)) ** 2)
        return float(np.sqrt(np.mean(errs))) if errs else float("nan")

    # STEP 6 — plots (same as your script)
    def plot_sweep(self, savepath="overfitting_vs_k.png"):
        import matplotlib.pyplot as plt
        r = self.sweep_results
        fig, axes = plt.subplots(2, 2, figsize=(12, 8))

        ax = axes[0, 0]
        ax.plot(r["k"], r["train_rmse"], marker="o", label="train RMSE")
        ax.plot(r["k"], r["test_rmse"],  marker="s", label="test RMSE")
        ax.set_xlabel("k"); ax.set_ylabel("RMSE")
        ax.set_title("RMSE vs k (overfitting)")
        ax.legend(); ax.grid(True)

        ax = axes[0, 1]
        ax.plot(r["k"], r["precision"], marker="o", label=f"precision@{self.eval_k}")
        ax.plot(r["k"], r["recall"],    marker="s", label=f"recall@{self.eval_k}")
        ax.set_xlabel("k"); ax.set_ylabel("score")
        ax.set_title(f"Precision / Recall @ {self.eval_k}")
        ax.legend(); ax.grid(True)

        ax = axes[1, 0]
        ax.plot(r["k"], r["coverage"], marker="o", color="purple")
        ax.set_xlabel("k"); ax.set_ylabel("coverage")
        ax.set_title("Catalogue coverage vs k")
        ax.grid(True)

        ax = axes[1, 1]
        ax.plot(r["k"], r["avg_pop"], marker="o", color="orange")
        ax.set_xlabel("k"); ax.set_ylabel("avg #ratings")
        ax.set_title("Avg popularity of recommended books")
        ax.grid(True)

        plt.tight_layout()
        plt.savefig(savepath, dpi=120)
        plt.show()


# main function
if __name__ == '__main__':

  # load the dataset
  db = BookData()
  db.load()
  # print a portion of the dataset
  db.print_full()
  db.inspect()
  # drop the implicit book rating rows
  # only keep the explicit ones rated
  # by the users
  db.get_explicit_ratings()

  db.split_explicit_rating_train_and_test()

  # the baseline model
  bm = BaselineModel(db)
  # global mean later used for RMSE
  bm.calc_global_mean()
  # useful states calculated at once
  bm.calc_book_stats()
  # check
  bm.calc_bayes_scores()
  # evaluate the baseline model
  bm.evaluate()

  # picks up db.explicit_ratings_full
  cm = CustomModel(db)
  # filter + split + matrix + similarity + baselines
  cm.prepare()
  # prints the k-sweep table, sets self.best_k
  cm.sweep_k()
  # baselines + confusion matrix at best_k
  cm.evaluate()
  # saves overfitting_vs_k.png
  cm.plot_sweep()


