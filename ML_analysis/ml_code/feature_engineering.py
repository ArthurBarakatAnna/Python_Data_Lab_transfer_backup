import numpy as np
from itertools import combinations, permutations
from gplearn.genetic import SymbolicTransformer




# ---------- dispatcher ----------

def feature_engineering_method(X_train, y_train, X_valid=None, feature_eng_param=None, feature_names=None):
    """
    function to select which method to use


        Args:
        X (ndarray): Input feature matrix.
        y (ndarray): Target labels.
        feature_names (list): List of original feature names.
        feat_select_param (dict): dict with all necessary parameters

    Returns:
        selected_X (ndarray): X reduced to top_k features.
        selected_features (list): Names of the selected features.
        scores (dict): Dictionary {feature_name: method score}.
    """
    if feature_eng_param is None:
        raise ValueError("feature_eng_param must be provided.")
    method = feature_eng_param.get("method", "classic")

    if method == "classic":
        return classic_feature_engineering(X_train, X_valid, feature_names, feature_eng_param)
    elif method == "gp":
        return gp_feature_engineering(X_train, X_valid, y_train, feature_names, feature_eng_param)
    else:
        raise ValueError("Unknown feature engineering method")


# ---------- classic FE ----------

def classic_feature_engineering(X_train, X_valid, feature_names, feature_eng_param):
    """
    Applies classic math transformations to both X_train and X_valid.

    Args:
        X_train (ndarray): Training set of shape (n_train, n_features).
        X_valid (ndarray): Validation set of shape (n_valid, n_features).
        feature_names (list): List of original feature names.
        feature_eng_param (dict): Dictionary containing:
            - "classic": {
                  "function_set": list of unary transforms
                                 (e.g. ['log','sqrt','square','cube','abs','inv','inv_square','exp']),
                  "function_set_pairs": list of pairwise transforms
                                        (e.g. ['mul','ratio','sum','diff']),
                  "augment": bool, if True, stack engineered features onto original.
              }

    Returns:
        X_train_augmented (ndarray): Transformed training set.
        X_valid_augmented (ndarray): Transformed validation set.
        eng_feature_names (list): Names of engineered features (AUGMENTÉS si augment=True).
    """
    if feature_names is None:
        feature_names = ensure_feature_names(X_train)
    # éviter des noms numériques bruts
    feature_names = [str(n) for n in feature_names]

    eps = 1e-8
    X_train = np.asarray(X_train)
    if X_valid is not None:
        X_valid = np.asarray(X_valid)
        if X_valid.shape[1] != X_train.shape[1]:
            raise ValueError("X_valid must have the same number of columns as X_train.")

    eng_train = []
    eng_valid = [] if X_valid is not None else None
    eng_feature_names = []

    classic_cfg = feature_eng_param.get("classic", {})
    funcs_unary = classic_cfg.get("function_set", [])
    funcs_pair = classic_cfg.get("function_set_pairs", [])
    augment = classic_cfg.get("augment", True)

    # ---------- unary transforms ----------
    for func in funcs_unary:
        for j, name in enumerate(feature_names):
            col_tr = X_train[:, j]
            col_va = X_valid[:, j] if X_valid is not None else None

            if func == 'log':
                tr = np.log(np.abs(col_tr) + eps)
                va = np.log(np.abs(col_va) + eps) if col_va is not None else None
                fname = f'log({name})'
            elif func == 'sqrt':
                tr = np.sqrt(np.abs(col_tr))
                va = np.sqrt(np.abs(col_va)) if col_va is not None else None
                fname = f'sqrt({name})'
            elif func == 'square':
                tr = np.power(col_tr, 2.0)
                va = np.power(col_va, 2.0) if col_va is not None else None
                fname = f'{name}^2'
            elif func == 'cube':
                tr = np.power(col_tr, 3.0)
                va = np.power(col_va, 3.0) if col_va is not None else None
                fname = f'{name}^3'
            elif func == 'inv':
                tr = 1.0 / (col_tr + eps)
                va = 1.0 / (col_va + eps) if col_va is not None else None
                fname = f'1/({name})'
            elif func == 'inv_square':
                tr = 1.0 / (np.power(col_tr, 2.0) + eps)
                va = 1.0 / (np.power(col_va, 2.0) + eps) if col_va is not None else None
                fname = f'1/({name}^2)'
            elif func == 'abs':
                tr = np.abs(col_tr)
                va = np.abs(col_va) if col_va is not None else None
                fname = f'abs({name})'
            elif func == 'exp':
                tr = np.exp(np.clip(col_tr, -50, 50))
                va = np.exp(np.clip(col_va, -50, 50)) if col_va is not None else None
                fname = f'exp({name})'
            else:
                raise ValueError(f"Unsupported function: {func}")

            eng_train.append(tr)
            if eng_valid is not None:
                eng_valid.append(va)
            eng_feature_names.append(fname)

    # ---------- pairwise transforms ----------
    n_features = X_train.shape[1]
    order_invariant = {'sum', 'mul'}
    order_sensitive = {'ratio', 'diff'}

    for func in funcs_pair:
        if func in order_invariant:
            iterator = combinations(range(n_features), 2)  # (i<j)
        elif func in order_sensitive:
            iterator = permutations(range(n_features), 2)  # (i,j) & (j,i)
        else:
            raise ValueError(f"Unsupported pair function: {func}")

        for i, j in iterator:
            c1_tr, c2_tr = X_train[:, i], X_train[:, j]
            c1_va = X_valid[:, i] if X_valid is not None else None
            c2_va = X_valid[:, j] if X_valid is not None else None
            n1, n2 = feature_names[i], feature_names[j]

            if func == 'mul':
                tr = c1_tr * c2_tr
                va = (c1_va * c2_va) if X_valid is not None else None
                fname = f'({n1}*{n2})'
            elif func == 'sum':
                tr = c1_tr + c2_tr
                va = (c1_va + c2_va) if X_valid is not None else None
                fname = f'({n1}+{n2})'
            elif func == 'ratio':
                tr = c1_tr / (c2_tr + eps)
                va = (c1_va / (c2_va + eps)) if X_valid is not None else None
                fname = f'({n1}/{n2})'
            elif func == 'diff':
                tr = c1_tr - c2_tr
                va = (c1_va - c2_va) if X_valid is not None else None
                fname = f'({n1}-{n2})'

            eng_train.append(tr)
            if eng_valid is not None:
                eng_valid.append(va)
            eng_feature_names.append(fname)

    # ---------- stack & augment ----------
    if eng_train:
        X_train_eng = np.column_stack(eng_train)
    else:
        X_train_eng = np.empty((X_train.shape[0], 0))

    if X_valid is not None:
        if eng_valid and len(eng_valid) > 0:
            X_valid_eng = np.column_stack(eng_valid)
        else:
            X_valid_eng = np.empty((X_valid.shape[0], 0))
    else:
        X_valid_eng = None

    if augment:
        X_train_augmented = np.hstack([X_train, X_train_eng]) if X_train_eng.size else X_train
        if X_valid is not None:
            X_valid_augmented = np.hstack([X_valid, X_valid_eng]) if X_valid_eng.size else X_valid
        else:
            X_valid_augmented = None
        augmented_names = list(feature_names) + eng_feature_names
    else:
        X_train_augmented = X_train_eng
        X_valid_augmented = X_valid_eng  # may be None
        augmented_names = eng_feature_names

    return X_train_augmented, X_valid_augmented, augmented_names


# ---------- GP FE ----------

def gp_feature_engineering(X_train, X_valid, y_train, feature_names, feature_eng_param):
    """
    Applies genetic programming feature engineering (SymbolicTransformer)
    to both X_train and X_valid, fitting only on the training set.

    Args:
        X_train (ndarray): Training set of shape (n_train, n_features).
        X_valid (ndarray): Validation set of shape (n_valid, n_features).
        y_train (ndarray): Training labels, used to guide the transformer.
        feature_names (list): Original feature names.
        feature_eng_param (dict): Dictionary containing:
            - "gp": {
                  "generations": int,
                  "population_size": int,
                  "hall_of_fame": int,
                  "function_set": list of functions,
                  "parsimony_coefficient": float,
                  "metric": str,  # 'logistic' for classification
                  "SEED": int
              }
            - "nb_feat_to_keep": int, number of new features to extract.

    Returns:
        X_train_augmented (ndarray): Training set augmented with engineered features.
        X_valid_augmented (ndarray): Validation set augmented with engineered features.
        eng_feature_names (list): Human-readable names of engineered features (AUGMENTÉS si augment=True).
    """
    if feature_names is None:
        feature_names = ensure_feature_names(X_train)
    feature_names = [str(n) for n in feature_names]

    X_train = np.asarray(X_train)
    if X_valid is not None:
        X_valid = np.asarray(X_valid)
        if X_valid.shape[1] != X_train.shape[1]:
            raise ValueError("X_valid must have the same number of columns as X_train.")

    # transformer expects regression labels, so cast to float
    y_train = y_train.astype(float)

    transformer = SymbolicTransformer(
        generations=feature_eng_param["gp"]["generations"],
        population_size=feature_eng_param["gp"]["population_size"],
        hall_of_fame=feature_eng_param["gp"]["hall_of_fame"],
        n_components=feature_eng_param["nb_feat_to_keep"],
        function_set=feature_eng_param["gp"]["function_set"],
        parsimony_coefficient=feature_eng_param["gp"]["parsimony_coefficient"],
        tournament_size=50,
        metric=feature_eng_param["gp"]["metric"],
        random_state=feature_eng_param["gp"]["SEED"],
        verbose=1
    )

    # fit on training data only
    transformer.fit(X_train, y_train)

    # NOTE: on suppose que ta fonction extract_symbolic_feature_names existe déjà dans ce module
    eng_feature_names, programs = extract_symbolic_feature_names(
        transformer,
        feature_names,
        top_n=feature_eng_param["nb_feat_to_keep"]
    )

    # Generate engineered features for train (always) and valid (optional)
    if programs:
        X_train_eng = np.column_stack([prog.execute(X_train) for prog in programs])
        if X_valid is not None:
            X_valid_eng = np.column_stack([prog.execute(X_valid) for prog in programs])
        else:
            X_valid_eng = None
    else:
        X_train_eng = np.empty((X_train.shape[0], 0))
        X_valid_eng = None if X_valid is None else np.empty((X_valid.shape[0], 0))

    # Augment (toujours renvoyer les noms AUGMENTÉS)
    X_train_augmented = np.hstack([X_train, X_train_eng]) if X_train_eng.size else X_train
    if X_valid is not None:
        X_valid_augmented = np.hstack([X_valid, X_valid_eng]) if (X_valid_eng is not None and X_valid_eng.size) else X_valid
    else:
        X_valid_augmented = None

    augmented_names = list(feature_names) + eng_feature_names

    return X_train_augmented, X_valid_augmented, augmented_names

# ---------- helpers (inchangés côté API) ----------

def ensure_feature_names(X):
    """Return a valid feature_names list. If None, generate readable f0, f1, ..."""
    n_features = np.asarray(X).shape[1]
    return [f"f{i}" for i in range(n_features)]