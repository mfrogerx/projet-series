# -*- coding: utf-8 -*-
"""
PREVISION DES PASSAGES VELO A RENNES
-----------------------------------
Fichiers attendus dans le meme dossier que ce script :
- donnees_combinees_journalier.xlsx (recommande)
- donnees_combinees_horaire.xlsx (facultatif, pour controles)

Objectifs :
1. Prevoir les passages des 7 prochains jours pour chaque compteur.
2. Mesurer l'apport de la meteo, des vacances et des jours feries.
3. Entraîner un modele global commun aux compteurs.
4. Signaler des observations inhabituelles (anomalies potentielles).
5. Evaluer l'effet d'un amenagement cyclable si sa date de mise en service
   est renseignee ci-dessous.

Installation :
    pip install pandas numpy scikit-learn matplotlib openpyxl requests

IMPORTANT :
Les fichiers transmis couvrent actuellement des donnees jusqu'en juillet 2026.
Pour faire une prevision des prochains jours reels, il faut d'abord actualiser
les comptages jusqu'a une date recente. Le script le signale automatiquement.
"""

from pathlib import Path
import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.inspection import permutation_importance

# ----------------------------- PARAMETRES -----------------------------

DOSSIER = Path(__file__).resolve().parent
FICHIER_JOURNALIER = DOSSIER / "donnees_combinees_journalier.xlsx"
FICHIER_HORAIRE = DOSSIER / "donnees_combinees_horaire.xlsx"

HORIZON_JOURS = 7
PART_TEST = 0.20
GRAINE = 42

# Renseigner une ligne par amenagement dont on connait la date de mise en service.
# Exemple :
# AMENAGEMENTS = [
#     {"compteur_id": 100045818, "date_mise_en_service": "2025-04-15",
#      "description": "Nouvelle piste cyclable"},
# ]
AMENAGEMENTS = []

# Seuil au-dela duquel on considere que le fichier est trop ancien
# pour parler de prevision "des prochains jours" a la date d'execution.
AGE_MAX_DONNEES_JOURS = 14

# A renseigner si les dates futures ne sont pas presentes dans le fichier :
# format YYYY-MM-DD. Exemple : JOURS_FERIES_FUTURS = ["2026-12-25"]
JOURS_FERIES_FUTURS = []
# Vacances scolaires de la zone B : dates comprises dans ces intervalles.
# Exemple : [("2026-12-19", "2027-01-04")]
VACANCES_FUTURES = []

# ----------------------------- OUTILS -----------------------------

def rmse(y_true, y_pred):
    return float(np.sqrt(mean_squared_error(y_true, y_pred)))


def charger_donnees():
    if not FICHIER_JOURNALIER.exists():
        raise FileNotFoundError(
            f"Fichier introuvable : {FICHIER_JOURNALIER}\n"
            "Placez ce script dans le meme dossier que le fichier Excel."
        )

    df = pd.read_excel(FICHIER_JOURNALIER)
    obligatoires = {
        "date", "compteur_id", "compteur_nom", "passages_total"
    }
    manquantes = obligatoires - set(df.columns)
    if manquantes:
        raise ValueError(f"Colonnes absentes du fichier journalier : {manquantes}")

    df["date"] = pd.to_datetime(df["date"], errors="coerce").dt.normalize()
    df["compteur_id"] = df["compteur_id"].astype(str)
    df["passages_total"] = pd.to_numeric(df["passages_total"], errors="coerce")
    df = df.dropna(subset=["date", "compteur_id", "passages_total"])

    # Ne pas traiter une journee incomplete comme une vraie faible frequentation.
    if "jour_complet" in df.columns:
        df = df[df["jour_complet"].fillna(0).astype(int) == 1].copy()

    df = df.sort_values(["compteur_id", "date"])
    df = df.drop_duplicates(["compteur_id", "date"], keep="last")

    if df.empty:
        raise ValueError("Aucune journee complete avec un nombre de passages valide.")

    print("\n--- CONTROLE DES DONNEES ---")
    print(f"Nombre de lignes exploitables : {len(df):,}")
    print(f"Nombre de compteurs : {df['compteur_id'].nunique()}")
    print(f"Periode : {df['date'].min().date()} au {df['date'].max().date()}")
    print("\nHistorique par compteur :")
    print(
        df.groupby(["compteur_id", "compteur_nom"])["date"]
          .agg(["count", "min", "max"]).to_string()
    )

    derniere_date = df["date"].max()
    age = (pd.Timestamp.today().normalize() - derniere_date).days
    print(f"\nDerniere date disponible : {derniere_date.date()}")
    print(f"Age des donnees : {age} jour(s)")
    if age > AGE_MAX_DONNEES_JOURS:
        print(
            "ATTENTION : les donnees sont anciennes. Les dates predites seront "
            "les 7 jours suivant la derniere observation, et non les 7 jours "
            "suivant aujourd'hui. Actualisez les comptages pour une prevision "
            "operationnelle."
        )
    return df


def ajouter_variables_calendrier(df):
    df = df.copy()
    d = df["date"]
    df["annee"] = d.dt.year
    df["mois"] = d.dt.month
    df["jour_mois"] = d.dt.day
    df["jour_semaine_num"] = d.dt.dayofweek
    df["weekend_calcule"] = (d.dt.dayofweek >= 5).astype(int)
    df["jour_annee"] = d.dt.dayofyear
    df["semaine_annee"] = d.dt.isocalendar().week.astype(int)

    # Variables cycliques : decembre et janvier sont proches, idem pour les jours.
    df["mois_sin"] = np.sin(2 * np.pi * df["mois"] / 12)
    df["mois_cos"] = np.cos(2 * np.pi * df["mois"] / 12)
    df["jour_semaine_sin"] = np.sin(2 * np.pi * df["jour_semaine_num"] / 7)
    df["jour_semaine_cos"] = np.cos(2 * np.pi * df["jour_semaine_num"] / 7)
    return df


def creer_variables_retard(df):
    """Les retards et moyennes mobiles sont calcules separement par compteur."""
    df = df.sort_values(["compteur_id", "date"]).copy()
    groupes = df.groupby("compteur_id", group_keys=False)["passages_total"]

    for retard in [1, 7, 14, 28]:
        df[f"lag_{retard}"] = groupes.shift(retard)

    df["moyenne_mobile_7"] = groupes.transform(
        lambda s: s.shift(1).rolling(7, min_periods=4).mean()
    )
    df["moyenne_mobile_28"] = groupes.transform(
        lambda s: s.shift(1).rolling(28, min_periods=14).mean()
    )
    df["ecart_type_7"] = groupes.transform(
        lambda s: s.shift(1).rolling(7, min_periods=4).std()
    )
    return df


def preparer_variables(df):
    df = ajouter_variables_calendrier(df)

    # Noms des variables de calendrier deja presents dans le fichier fusionne.
    colonnes_binaires = [
        "weekend", "jour_ferie", "vacances_scolaires_zone_b",
        "greve_nationale", "confinement_flag"
    ]
    for col in colonnes_binaires:
        if col not in df.columns:
            df[col] = 0
        df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0)

    colonnes_meteo = [
        "temperature_moy_c", "temperature_min_c", "temperature_max_c",
        "precipitation_totale_mm", "pluie_totale_mm",
        "vent_moy_kmh", "vent_max_kmh", "humidite_moy_pct"
    ]
    for col in colonnes_meteo:
        if col not in df.columns:
            df[col] = np.nan
        df[col] = pd.to_numeric(df[col], errors="coerce")

    df = creer_variables_retard(df)
    return df


FEATURES_NUM = [
    "annee", "mois", "jour_mois", "jour_semaine_num", "weekend_calcule",
    "jour_annee", "semaine_annee", "mois_sin", "mois_cos",
    "jour_semaine_sin", "jour_semaine_cos",
    "weekend", "jour_ferie", "vacances_scolaires_zone_b",
    "greve_nationale", "confinement_flag",
    "temperature_moy_c", "temperature_min_c", "temperature_max_c",
    "precipitation_totale_mm", "pluie_totale_mm",
    "vent_moy_kmh", "vent_max_kmh", "humidite_moy_pct",
    "lag_1", "lag_7", "lag_14", "lag_28",
    "moyenne_mobile_7", "moyenne_mobile_28", "ecart_type_7"
]
FEATURES_CAT = ["compteur_id"]
CIBLE = "passages_total"


def construire_modele():
    numerique = Pipeline(steps=[
        ("imputation", SimpleImputer(strategy="median"))
    ])
    categoriel = Pipeline(steps=[
        ("imputation", SimpleImputer(strategy="most_frequent")),
        ("encodage", OneHotEncoder(handle_unknown="ignore"))
    ])
    preparation = ColumnTransformer(transformers=[
        ("num", numerique, FEATURES_NUM),
        ("cat", categoriel, FEATURES_CAT)
    ])
    modele = RandomForestRegressor(
        n_estimators=350,
        min_samples_leaf=2,
        max_features=0.85,
        random_state=GRAINE,
        n_jobs=-1
    )
    return Pipeline(steps=[
        ("preparation", preparation),
        ("modele", modele)
    ])


def evaluation_temporelle(df_features):
    # On garde les lignes pour lesquelles les retards principaux existent.
    data = df_features.dropna(subset=["lag_1", "lag_7", CIBLE]).copy()
    dates = np.sort(data["date"].unique())
    if len(dates) < 60:
        raise ValueError(
            "Historique insuffisant apres creation des retards. "
            "Il faut idealement plusieurs mois de donnees quotidiennes."
        )

    date_coupure = dates[max(1, int(len(dates) * (1 - PART_TEST)))]
    train = data[data["date"] < date_coupure].copy()
    test = data[data["date"] >= date_coupure].copy()

    X_train = train[FEATURES_NUM + FEATURES_CAT]
    y_train = train[CIBLE]
    X_test = test[FEATURES_NUM + FEATURES_CAT]
    y_test = test[CIBLE]

    modele = construire_modele()
    modele.fit(X_train, y_train)
    predictions = np.maximum(0, modele.predict(X_test))

    print("\n--- EVALUATION SUR UNE PERIODE FUTURE NON UTILISEE A L'ENTRAINEMENT ---")
    print(f"Date de coupure : {pd.Timestamp(date_coupure).date()}")
    print(f"Observations entrainement : {len(train)}")
    print(f"Observations test : {len(test)}")
    print(f"MAE  : {mean_absolute_error(y_test, predictions):.2f} passages")
    print(f"RMSE : {rmse(y_test, predictions):.2f} passages")
    if y_test.nunique() > 1:
        print(f"R²   : {r2_score(y_test, predictions):.3f}")

    # Comparaison avec une baseline simple : meme jour de la semaine precedente.
    baseline = test["lag_7"].clip(lower=0)
    print(f"MAE baseline lag_7 : {mean_absolute_error(y_test, baseline):.2f} passages")

    resultats = test[[
        "date", "compteur_id", "compteur_nom", CIBLE
    ]].copy()
    resultats["prediction_modele"] = predictions
    resultats["prediction_lag_7"] = baseline.values
    resultats["erreur_absolue"] = np.abs(
        resultats[CIBLE] - resultats["prediction_modele"]
    )
    resultats.to_excel(DOSSIER / "evaluation_modele.xlsx", index=False)

    # Importance par permutation sur le jeu de test.
    try:
        imp = permutation_importance(
            modele, X_test, y_test,
            n_repeats=2, random_state=GRAINE,
            scoring="neg_mean_absolute_error", n_jobs=1
        )
        importance = pd.DataFrame({
            "variable": FEATURES_NUM + FEATURES_CAT,
            "importance": imp.importances_mean
        }).sort_values("importance", ascending=False)
        importance.to_excel(DOSSIER / "importance_variables.xlsx", index=False)

        top = importance.head(12).sort_values("importance")
        plt.figure(figsize=(9, 6))
        plt.barh(top["variable"], top["importance"])
        plt.title("Importance des variables (permutation)")
        plt.xlabel("Baisse du score lorsque la variable est melangee")
        plt.tight_layout()
        plt.savefig(DOSSIER / "importance_variables.png", dpi=150)
        plt.close()
    except Exception as e:
        print("Importance des variables non calculee :", e)

    return modele, train, test, resultats


def detecter_anomalies(test_resultats):
    """Detection simple des erreurs de prevision anormalement elevees."""
    sorties = []
    for compteur, groupe in test_resultats.groupby("compteur_id"):
        med = groupe["erreur_absolue"].median()
        mad = np.median(np.abs(groupe["erreur_absolue"] - med))
        seuil = med + 3 * max(1.4826 * mad, 1.0)
        g = groupe.copy()
        g["seuil_anomalie"] = seuil
        g["anomalie_potentielle"] = g["erreur_absolue"] > seuil
        sorties.append(g)

    if sorties:
        anomalies = pd.concat(sorties).sort_values("erreur_absolue", ascending=False)
    else:
        anomalies = pd.DataFrame()

    anomalies.to_excel(DOSSIER / "anomalies_potentielles.xlsx", index=False)
    print("\n--- ANOMALIES POTENTIELLES ---")
    if not anomalies.empty:
        print(anomalies[anomalies["anomalie_potentielle"]][
            ["date", "compteur_id", "compteur_nom", CIBLE,
             "prediction_modele", "erreur_absolue"]
        ].head(20).to_string(index=False))
    print(
        "Une anomalie statistique n'est pas automatiquement une panne : "
        "il faut verifier les travaux, evenements et incidents connus."
    )
    return anomalies


def meteo_prevision_open_meteo(lat, lon, dates_cibles):
    """
    Recupere les previsions horaires Open-Meteo et les agrege par jour.
    Retourne None si les dates demandees ne sont pas dans la fenetre de prevision.
    """
    try:
        import requests
        url = "https://api.open-meteo.com/v1/forecast"
        params = {
            "latitude": float(lat),
            "longitude": float(lon),
            "hourly": (
                "temperature_2m,precipitation,rain,wind_speed_10m,"
                "relative_humidity_2m"
            ),
            "timezone": "Europe/Paris",
            "forecast_days": 16
        }
        rep = requests.get(url, params=params, timeout=30)
        rep.raise_for_status()
        js = rep.json()
        h = pd.DataFrame(js["hourly"])
        h["datetime"] = pd.to_datetime(h["time"])
        h["date"] = h["datetime"].dt.normalize()
        jour = h.groupby("date").agg(
            temperature_moy_c=("temperature_2m", "mean"),
            temperature_min_c=("temperature_2m", "min"),
            temperature_max_c=("temperature_2m", "max"),
            precipitation_totale_mm=("precipitation", "sum"),
            pluie_totale_mm=("rain", "sum"),
            vent_moy_kmh=("wind_speed_10m", "mean"),
            vent_max_kmh=("wind_speed_10m", "max"),
            humidite_moy_pct=("relative_humidity_2m", "mean")
        )
        dates_cibles = pd.DatetimeIndex(dates_cibles)
        if not set(dates_cibles).issubset(set(jour.index)):
            return None
        return jour.reindex(dates_cibles).reset_index()
    except Exception as e:
        print("Recuperation meteo Open-Meteo impossible :", e)
        return None


def meteo_climatologique(df, dates_cibles):
    """
    Repli si l'API ne fournit pas les dates : moyenne historique par mois.
    Ce n'est PAS une prevision meteorologique.
    """
    cols = [
        "temperature_moy_c", "temperature_min_c", "temperature_max_c",
        "precipitation_totale_mm", "pluie_totale_mm",
        "vent_moy_kmh", "vent_max_kmh", "humidite_moy_pct"
    ]
    hist = df.copy()
    hist["mois"] = hist["date"].dt.month
    moyennes = hist.groupby("mois")[cols].mean(numeric_only=True)
    lignes = []
    for date in dates_cibles:
        mois = date.month
        vals = moyennes.loc[mois].to_dict() if mois in moyennes.index else {}
        lignes.append({"date": date, **vals})
    return pd.DataFrame(lignes)


def calendrier_futur(df, dates_cibles):
    """Construit les variables calendaires futures a partir de l'historique."""
    lignes = []
    for date in dates_cibles:
        ligne = {"date": date}
        # Les jours feries et vacances sont renseignables automatiquement
        # si la date existe dans le calendrier historique.
        hist_date = df[df["date"] == date]
        if len(hist_date):
            for c in [
                "jour_ferie", "vacances_scolaires_zone_b",
                "weekend", "greve_nationale", "confinement_flag"
            ]:
                ligne[c] = hist_date[c].iloc[0] if c in hist_date else 0
        else:
            ligne["jour_ferie"] = int(
                date.strftime("%Y-%m-%d") in JOURS_FERIES_FUTURS
            )
            en_vacances = any(
                pd.Timestamp(debut) <= date <= pd.Timestamp(fin)
                for debut, fin in VACANCES_FUTURES
            )
            ligne["vacances_scolaires_zone_b"] = int(en_vacances)
            ligne["weekend"] = int(date.dayofweek >= 5)
            ligne["greve_nationale"] = 0
            ligne["confinement_flag"] = 0
        lignes.append(ligne)
    return pd.DataFrame(lignes)


def prevoir_prochains_jours(df, modele):
    derniere_date = df["date"].max()
    dates_futures = pd.date_range(
        derniere_date + pd.Timedelta(days=1),
        periods=HORIZON_JOURS, freq="D"
    )

    lat = df["latitude"].dropna().mean() if "latitude" in df else 48.11
    lon = df["longitude"].dropna().mean() if "longitude" in df else -1.68

    meteo = meteo_prevision_open_meteo(lat, lon, dates_futures)
    if meteo is None:
        print(
            "\nMeteo future indisponible pour les dates demandees : "
            "utilisation des moyennes historiques par mois. "
            "Ce repli n'est pas une prevision meteorologique."
        )
        meteo = meteo_climatologique(df, dates_futures)

    cal = calendrier_futur(df, dates_futures)
    calendrier_meteo = cal.merge(meteo, on="date", how="left")

    predictions = []
    for compteur, hist in df.groupby("compteur_id"):
        hist = hist.sort_values("date").copy()
        nom = hist["compteur_nom"].iloc[-1]

        # Dictionnaire date -> passages. Les jours absents restent absents
        # (ils ne sont jamais transformes artificiellement en zero).
        valeurs_par_date = (
            hist.dropna(subset=["passages_total"])
                .set_index("date")["passages_total"].to_dict()
        )

        for date in dates_futures:
            row = calendrier_meteo.loc[
                calendrier_meteo["date"] == date
            ].iloc[0].to_dict()
            row["compteur_id"] = str(compteur)
            row["compteur_nom"] = nom

            row["annee"] = date.year
            row["mois"] = date.month
            row["jour_mois"] = date.day
            row["jour_semaine_num"] = date.dayofweek
            row["weekend_calcule"] = int(date.dayofweek >= 5)
            row["jour_annee"] = date.dayofyear
            row["semaine_annee"] = int(date.isocalendar().week)
            row["mois_sin"] = np.sin(2 * np.pi * date.month / 12)
            row["mois_cos"] = np.cos(2 * np.pi * date.month / 12)
            row["jour_semaine_sin"] = np.sin(2 * np.pi * date.dayofweek / 7)
            row["jour_semaine_cos"] = np.cos(2 * np.pi * date.dayofweek / 7)

            def valeur_a(date_ref):
                return valeurs_par_date.get(date_ref, np.nan)

            row["lag_1"] = valeur_a(date - pd.Timedelta(days=1))
            row["lag_7"] = valeur_a(date - pd.Timedelta(days=7))
            row["lag_14"] = valeur_a(date - pd.Timedelta(days=14))
            row["lag_28"] = valeur_a(date - pd.Timedelta(days=28))

            precedentes7 = [
                valeur_a(date - pd.Timedelta(days=i)) for i in range(1, 8)
            ]
            val7 = np.array(precedentes7, dtype=float)
            row["moyenne_mobile_7"] = (
                np.nanmean(val7) if np.isfinite(val7).any() else np.nan
            )
            row["ecart_type_7"] = (
                np.nanstd(val7, ddof=1) if np.isfinite(val7).sum() > 1 else np.nan
            )

            precedentes28 = [
                valeur_a(date - pd.Timedelta(days=i)) for i in range(1, 29)
            ]
            val28 = np.array(precedentes28, dtype=float)
            row["moyenne_mobile_28"] = (
                np.nanmean(val28) if np.isfinite(val28).any() else np.nan
            )

            X = pd.DataFrame([row])[FEATURES_NUM + FEATURES_CAT]
            pred = max(0.0, float(modele.predict(X)[0]))

            # Prévision récursive : la prédiction du jour devient une valeur
            # retardée pour les jours suivants.
            valeurs_par_date[date] = pred

            predictions.append({
                "date": date,
                "compteur_id": str(compteur),
                "compteur_nom": nom,
                "passages_prevus": pred,
                "temperature_moy_c": row.get("temperature_moy_c", np.nan),
                "precipitation_totale_mm": row.get("precipitation_totale_mm", np.nan),
                "jour_ferie": row.get("jour_ferie", 0),
                "vacances_scolaires_zone_b": row.get("vacances_scolaires_zone_b", 0)
            })

    previsions = pd.DataFrame(predictions)
    previsions.to_excel(DOSSIER / "previsions_7_jours_par_compteur.xlsx", index=False)

    for compteur, groupe in previsions.groupby("compteur_id"):
        plt.figure(figsize=(10, 4))
        plt.plot(groupe["date"], groupe["passages_prevus"], marker="o")
        plt.title(f"Prévisions – {groupe['compteur_nom'].iloc[0]}")
        plt.xlabel("Date")
        plt.ylabel("Passages prévus")
        plt.xticks(rotation=45)
        plt.tight_layout()
        plt.savefig(DOSSIER / f"prevision_compteur_{compteur}.png", dpi=150)
        plt.close()

    print("\n--- PREVISIONS ---")
    print(previsions.to_string(index=False))
    return previsions


def analyser_amenagements(df):
    if not AMENAGEMENTS:
        print(
            "\n--- EFFET D'UN AMENAGEMENT ---\n"
            "Aucune date d'amenagement renseignee. Ajoutez les dates dans "
            "AMENAGEMENTS en haut du script pour lancer cette analyse."
        )
        return

    sorties = []
    for amenagement in AMENAGEMENTS:
        compteur = str(amenagement["compteur_id"])
        date_effet = pd.Timestamp(amenagement["date_mise_en_service"]).normalize()
        avant = df[
            (df["compteur_id"] == compteur) &
            (df["date"] >= date_effet - pd.Timedelta(days=28)) &
            (df["date"] < date_effet)
        ]["passages_total"].dropna()
        apres = df[
            (df["compteur_id"] == compteur) &
            (df["date"] >= date_effet) &
            (df["date"] < date_effet + pd.Timedelta(days=28))
        ]["passages_total"].dropna()

        moy_avant = avant.mean() if len(avant) else np.nan
        moy_apres = apres.mean() if len(apres) else np.nan
        variation = (
            (moy_apres / moy_avant - 1) * 100
            if pd.notna(moy_avant) and moy_avant != 0 and pd.notna(moy_apres)
            else np.nan
        )
        sorties.append({
            "compteur_id": compteur,
            "amenagement": amenagement.get("description", ""),
            "date_mise_en_service": date_effet,
            "jours_valides_avant": len(avant),
            "jours_valides_apres": len(apres),
            "moyenne_28j_avant": moy_avant,
            "moyenne_28j_apres": moy_apres,
            "variation_pct": variation
        })

    resultat = pd.DataFrame(sorties)
    resultat.to_excel(DOSSIER / "effet_amenagements_a_verifier.xlsx", index=False)
    print("\n--- COMPARAISON AVANT / APRES AMENAGEMENT ---")
    print(resultat.to_string(index=False))
    print(
        "Attention : cette comparaison descriptive ne prouve pas un effet causal. "
        "Il faut tenir compte de la saison, de la meteo, des travaux et d'un "
        "eventuel compteur temoin."
    )


def main():
    df = charger_donnees()
    df_model = preparer_variables(df)

    modele, train, test, evaluation = evaluation_temporelle(df_model)
    detecter_anomalies(evaluation)

    # Re-entrainement final sur toutes les observations disponibles.
    complet = df_model.dropna(subset=["lag_1", "lag_7", CIBLE]).copy()
    modele_final = construire_modele()
    modele_final.fit(
        complet[FEATURES_NUM + FEATURES_CAT],
        complet[CIBLE]
    )

    prevoir_prochains_jours(df, modele_final)
    analyser_amenagements(df)

    print("\nFichiers generes dans :", DOSSIER)
    print("- evaluation_modele.xlsx")
    print("- importance_variables.xlsx et importance_variables.png")
    print("- anomalies_potentielles.xlsx")
    print("- previsions_7_jours_par_compteur.xlsx")
    print("- graphiques de prevision par compteur")


if __name__ == "__main__":
    main()
