"""
feature_engineering.py

Contain functions to create new feature based on our current features.
"""
from gplearn.genetic import SymbolicTransformer


def gp_feature_engineering(X,X_train,y_train,feature_eng_param):

    # unfortunately, transformer only looks at regression, so transform y_train into a float and apply it.
    y_train = y_train.astype(float)  # IMPORTANT

    transformer = SymbolicTransformer(
        generations=feature_eng_param["gp"]["generations"],
        population_size=feature_eng_param["gp"]["population_size"],
        hall_of_fame=100,
        n_components=feature_eng_param["nb_feat_to_keep"],  # Number of new features to extract
        function_set=feature_eng_param["gp"]["function_set"],
        parsimony_coefficient=0.01,
        metric='pearson',  # target is classification
        random_state=feature_eng_param["gp"]["SEED"],
        verbose=1
    )

    transformer.fit(X_train, y_train)
    # Generate new engineered features
    X_eng = transformer.transform(X)

    for i, program in enumerate(transformer._best_programs):
        print(f"Feature {i}: {program}")

    return X_eng


