"""
feature_engineering.py

Contain functions to create new feature based on our current features.
"""
from gplearn.genetic import SymbolicTransformer
import numpy as np
from itertools import combinations

def classic_feature_engineering(X,feature_names,feature_eng_param):
    """
        Applies classic math transformations to each feature in X.

        Parameters:
        - X: ndarray of shape (n_samples, n_features)
        - feature_names: list of original feature names
        - function_set: list of string transformations like ['log', 'sqrt', 'square']

        Returns:
        - X_eng: ndarray of new features (transformed)
        - eng_feature_names: list of names like 'log(Glucose)', 'sqrt(Creatine)', etc.
        """
    X = np.asarray(X)
    eng_features = []
    eng_feature_names = []

    # first run the classical version with mono feature
    for func in feature_eng_param["classic"]["function_set"]:
        for i, name in enumerate(feature_names):
            col = X[:, i]

            # Apply transformation with protection
            if func == 'log':
                transformed = np.log(np.abs(col) + 1e-8)
                fname = f'log({name})'
            elif func == 'sqrt':
                transformed = np.sqrt(np.abs(col))
                fname = f'sqrt({name})'
            elif func == 'square':
                transformed = np.power(col, 2)
                fname = f'{name}^2'
            elif func == 'cube':
                transformed = np.power(col, 3)
                fname = f'{name}^3'
            elif func == 'inv':
                transformed = 1 / (col + 1e-8)
                fname = f'1/({name})'
            elif func == 'inv_square':
                transformed = 1 / (np.power(col,2) + 1e-8)
                fname = f'1/({name})'
            elif func == 'abs':
                transformed = np.abs(col)
                fname = f'abs({name})'
            elif func == 'exp':
                transformed = np.exp(col)
                fname = f'exp({name})'
            else:
                raise ValueError(f"Unsupported function: {func}")

            eng_features.append(transformed)
            eng_feature_names.append(fname)
    # then compute the relationship between two features
    from itertools import permutations

    # Pairwise combinations
    for func in feature_eng_param["classic"]["function_set_pairs"]:
        for i, j in combinations(range(X.shape[1]), 2):  # ordered pairs, i ≠ j
            col1 = X[:, i]
            col2 = X[:, j]
            name1 = feature_names[i]
            name2 = feature_names[j]

            if func == 'mul':
                transformed = col1 * col2
                fname = f'({name1}*{name2})'
            elif func == 'ratio':
                transformed = col1 / (col2 + 1e-8)
                fname = f'({name1}/{name2})'
            elif func == 'diff':
                transformed = col1 - col2
                fname = f'({name1}-{name2})'
            elif func == 'sum':
                transformed = col1 + col2
                fname = f'({name1}+{name2})'
            else:
                raise ValueError(f"Unsupported pair function: {func}")

            eng_features.append(transformed)
            eng_feature_names.append(fname)

    X_eng = np.column_stack(eng_features)

    return X_eng, eng_feature_names


def gp_feature_engineering(X, X_train, y_train, feature_names, feature_eng_param):
    # unfortunately, transformer only looks at regression, so transform y_train into a float and apply it.
    y_train = y_train.astype(float)  # IMPORTANT

    transformer = SymbolicTransformer(
        generations=feature_eng_param["gp"]["generations"],
        population_size=feature_eng_param["gp"]["population_size"],
        hall_of_fame=feature_eng_param["gp"]["hall_of_fame"],
        n_components=feature_eng_param["nb_feat_to_keep"],  # Number of new features to extract
        function_set=feature_eng_param["gp"]["function_set"],
        parsimony_coefficient=feature_eng_param["gp"]["parsimony_coefficient"],
        tournament_size = 50,
        metric=feature_eng_param["gp"]["metric"],  # target is classification
        random_state=feature_eng_param["gp"]["SEED"],
        verbose=1
    )

    transformer.fit(X_train, y_train)

    # Extract top-N unique expressions and corresponding programs
    eng_feature_names, programs = extract_symbolic_feature_names(
        transformer,
        feature_names,
        top_n=feature_eng_param["nb_feat_to_keep"]
    )

    # Generate X_eng from selected engineered features
    X_eng = np.column_stack([prog.execute(X) for prog in programs])

    for i, feat in enumerate(eng_feature_names):
        print(f"Feature {i}: {feat}")

    return X_eng, eng_feature_names


def extract_symbolic_feature_names(transformer, feature_names, top_n=10):
    """
    Converts gplearn symbolic expressions into human-readable strings
    with actual feature names, and returns top N unique ones.

    Parameters:
    - transformer: fitted SymbolicTransformer object
    - feature_names: list of feature names in X
    - top_n: number of unique features to return

    Returns:
    - unique_exprs: list of cleaned, human-readable symbolic feature strings
    - unique_programs: list of matching program objects (for executing)
    """

    def clean_expression(expr, feature_names):
        import re

        # Replace variable placeholders with actual names
        expr = re.sub(r'X(\d+)', lambda m: feature_names[int(m.group(1))], expr)

        # Recursive parsing
        def parse_expression(expr):
            pattern = r'(\w+)\((.+)\)'
            match = re.match(pattern, expr)
            if not match:
                return expr

            op, args = match.groups()
            args = split_args(args)

            # Binary operations
            if op in ['add', 'sub', 'mul', 'div']:
                symbols = {'add': '+', 'sub': '-', 'mul': '*', 'div': '/'}
                left = parse_expression(args[0])
                right = parse_expression(args[1])
                return f'({left} {symbols[op]} {right})'

            # Unary operations
            elif op in ['log', 'sqrt', 'sin', 'cos', 'tan', 'abs']:
                inner = parse_expression(args[0])
                return f'{op}({inner})'

            elif op == 'neg':
                inner = parse_expression(args[0])
                return f'-({inner})'

            elif op == 'inv':
                inner = parse_expression(args[0])
                return f'1/({inner})'

            else:
                return expr  # Base case

        def split_args(args_str):
            depth = 0
            args = []
            current_arg = ''
            for char in args_str:
                if char == ',' and depth == 0:
                    args.append(current_arg.strip())
                    current_arg = ''
                else:
                    if char == '(':
                        depth += 1
                    elif char == ')':
                        depth -= 1
                    current_arg += char
            args.append(current_arg.strip())
            return args

        return parse_expression(expr)

    seen = set()
    unique_exprs = []
    unique_programs = []

    for program in transformer._best_programs:
        expr_str = str(program)
        readable_expr = clean_expression(expr_str, feature_names)
        if readable_expr not in seen:
            seen.add(readable_expr)
            unique_exprs.append(readable_expr)
            unique_programs.append(program)
        if len(unique_exprs) >= top_n:
            break

    return unique_exprs, unique_programs
