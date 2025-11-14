"""
Analyse descriptive du dataset des joueurs et de leurs blessures.
Ce script :
 - charge `players_dataset.csv`
 - nettoie et filtre les colonnes pertinentes
 - liste les types de blessures
 - génère des visualisations (pie chart, histogrammes, boxplots)
 - enlève les joueurs sans historique de blessures
 - étudie l'influence de l'âge sur les blessures (focus blessures musculaires)
 - analyse les blessures de type 'ill'
 - calcule et analyse les temps de récupération
 - crée un dataframe sans entrées sans durée de récupération
 - trace les temps de récupération pour ankle, hamstring et ligament croisé (ACL)
 - compare occurrence et recovery de ligament croisé pour joueurs >25 vs <=25
 - liste top 5 blessures avec le plus long temps moyen de récupération
 - ajoute une colonne BMI et analyse relation BMI vs blessures et recovery
 - analyse relation richesse du club vs fréquence de blessures et recovery

Usage :
 python analyser.py

Sorties :
 - fichiers PNG dans ./outputs/
 - fichier nettoyé ./outputs/players_dataset_cleaned.csv

"""

import ast
import os
import re
from datetime import datetime

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns


OUTPUT_DIR = "outputs"
os.makedirs(OUTPUT_DIR, exist_ok=True)


def safe_literal_eval(x):
    """Convertit une chaîne contenant une structure Python (list/tuple) en objet Python.
    Si la conversion échoue, retourne une valeur par défaut (list() ou None selon le contenu).
    """
    if pd.isna(x):
        return []
    if isinstance(x, (list, tuple)):
        return x
    try:
        return ast.literal_eval(x)
    except Exception:
        # fallback: si la chaîne ressemble à '[]' ou ''
        s = str(x).strip()
        if s == "[]" or s == "":
            return []
        return []


def parse_club_value(s):
    """Parse strings like '€50.00m' into numeric euros.
    Retourne float (euros) ou NaN.
    """
    if pd.isna(s):
        return np.nan
    try:
        s = str(s).replace('\u20ac', '').replace('€', '').strip()
        # handle 'm' and 'Th.' or 'k'
        if s.endswith('m'):
            return float(s[:-1].replace(',', '.')) * 1e6
        if s.endswith('k'):
            return float(s[:-1].replace(',', '.')) * 1e3
        # plain number
        return float(s.replace(',', '.'))
    except Exception:
        return np.nan


def parse_height(h):
    # espere metre comme '1.85' ou '1,85'
    try:
        if pd.isna(h):
            return np.nan
        return float(str(h).replace(',', '.'))
    except Exception:
        return np.nan


def parse_weight(w):
    # suppose kg, peut contenir 'kg'
    try:
        if pd.isna(w):
            return np.nan
        s = str(w).lower().replace('kg', '').replace(',', '.').strip()
        return float(re.findall(r"[0-9]+\.?[0-9]*", s)[0])
    except Exception:
        return np.nan


def parse_recovery_time(t):
    """Parse les durées extraites : recherche un nombre et une unité.
    Retourne durée en jours (approx) ou np.nan si impossible.
    Exemples acceptés : '6 weeks', '21 days', '3', '14'
    """
    if pd.isna(t):
        return np.nan
    s = str(t).strip().lower()
    # extract first number
    m = re.search(r"(\d+\.?\d*)", s)
    if not m:
        return np.nan
    val = float(m.group(1))
    # find unit
    if 'week' in s or (s.endswith('w') and len(s) <= 3):
        return val * 7
    if 'day' in s or (s.endswith('d') and len(s) <= 3):
        return val
    if 'month' in s or 'mo' in s:
        return val * 30
    # default assume days
    return val


def flatten_injuries(df):
    """Créer un DataFrame plat des blessures: une ligne par blessure avec référence au joueur."""
    rows = []
    for _, r in df.iterrows():
        injuries = r['injuries_parsed']
        if not injuries:
            continue
        for inj in injuries:
            # inj expected tuple (season, injury_type, time_out)
            try:
                season, inj_type, time_out = inj
            except Exception:
                # si format inattendu, tenter de décomposer
                parts = list(inj) if isinstance(inj, (list, tuple)) else [inj]
                season = parts[0] if len(parts) > 0 else None
                inj_type = parts[1] if len(parts) > 1 else str(parts[0])
                time_out = parts[2] if len(parts) > 2 else None
            rows.append({
                'id': r['id'],
                'name': r['name'],
                'club': r['club'],
                'club_value': r.get('club_value', np.nan),
                'birth': r.get('birth', None),
                'height': r.get('height', None),
                'weight': r.get('weight', None),
                'age': r.get('age', None),
                'injury_season': season,
                'injury_type': inj_type,
                'time_out_raw': time_out
            })
    return pd.DataFrame(rows)


def main():
    # ------------------ Chargement -----------------------------------------
    fn = 'players_dataset.csv'
    if not os.path.exists(fn):
        print(f"Fichier {fn} introuvable. Exécutez d'abord le script de scraping.")
        return
    df = pd.read_csv(fn, encoding='utf-8-sig')

    # Sélection des colonnes utiles (si elles existent)
    want_cols = ['id', 'name', 'club', 'club_value', 'birth', 'height', 'weight', 'country', 'role', 'foot', 'transfers', 'injuries']
    existing = [c for c in want_cols if c in df.columns]
    df = df[existing].copy()

    # Parsing des colonnes
    df['injuries_parsed'] = df['injuries'].apply(safe_literal_eval) if 'injuries' in df.columns else [[] for _ in range(len(df))]

    # parse numeric features
    df['club_value_eur'] = df['club_value'].apply(parse_club_value) if 'club_value' in df.columns else np.nan
    df['height_m'] = df['height'].apply(parse_height) if 'height' in df.columns else np.nan
    df['weight_kg'] = df['weight'].apply(parse_weight) if 'weight' in df.columns else np.nan

    # age: parse birth if possible
    def parse_birth_to_age(b):
        if pd.isna(b):
            return np.nan
        s = str(b)
        # try YYYY-MM-DD
        try:
            if re.match(r"\d{4}-\d{2}-\d{2}", s):
                bd = datetime.strptime(s, "%Y-%m-%d")
                return (datetime.today() - bd).days / 365.25
            # year only
            if re.match(r"\d{4}$", s):
                return datetime.today().year - int(s)
        except Exception:
            return np.nan
        return np.nan

    df['age'] = df['birth'].apply(parse_birth_to_age) if 'birth' in df.columns else np.nan

    # BMI
    df['bmi'] = df.apply(lambda r: (r['weight_kg'] / (r['height_m']**2)) if pd.notna(r.get('weight_kg')) and pd.notna(r.get('height_m')) and r['height_m']>0 else np.nan, axis=1)

    # enlever joueurs sans historique de blessures
    df_with_inj = df[df['injuries_parsed'].apply(lambda x: bool(x))].copy()
    print(f"Joueurs initiaux: {len(df)}, joueurs avec blessures: {len(df_with_inj)}")

    # flatten injuries
    inj_df = flatten_injuries(df_with_inj)
    if inj_df.empty:
        print("Aucune blessure trouvée après aplatissement. Fin de l'analyse.")
        return

    # nettoyage champs injury_type et time_out
    inj_df['injury_type_clean'] = inj_df['injury_type'].astype(str).str.strip().str.lower()
    inj_df['time_out_parsed_days'] = inj_df['time_out_raw'].apply(parse_recovery_time)

    # Liste des types d'injuries existantes
    types_counts = inj_df['injury_type_clean'].value_counts()
    print('\nTop 20 types de blessures:')
    print(types_counts.head(20))

    # Pie chart for top types
    top = types_counts.head(10)
    plt.figure(figsize=(8, 8))
    top.plot.pie(autopct='%1.1f%%', ylabel='', title='Top 10 types de blessures')
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, 'injury_types_pie.png'))
    plt.close()

    # Analyse de l'age vs nb blessures
    # compter blessures par joueur
    injuries_per_player = inj_df.groupby('id').size().rename('inj_count').reset_index()
    inj_count_age = injuries_per_player.merge(df[['id', 'age']], on='id', how='left')
    plt.figure(figsize=(8, 5))
    sns.scatterplot(data=inj_count_age, x='age', y='inj_count', alpha=0.6)
    plt.title('Nombre de blessures vs âge')
    plt.savefig(os.path.join(OUTPUT_DIR, 'injuries_vs_age_scatter.png'))
    plt.close()

    # Focus blessures musculaires (match 'muscl', 'hamstring')
    mask_muscle = inj_df['injury_type_clean'].str.contains('muscl') | inj_df['injury_type_clean'].str.contains('hamstring')
    muscle_df = inj_df[mask_muscle].copy()
    print(f"Nombre d'enregistrements blessures musculaires: {len(muscle_df)}")

    # Compare last two seasons for muscle injuries: on prend les deux saisons les plus récentes présentes
    try:
        seasons = sorted(muscle_df['injury_season'].dropna().unique())
        if len(seasons) >= 2:
            last_two = seasons[-2:]
            c = muscle_df[muscle_df['injury_season'].isin(last_two)]['injury_season'].value_counts()
            c.plot(kind='bar', title='Comparaison blessures musculaires - deux dernières saisons')
            plt.tight_layout()
            plt.savefig(os.path.join(OUTPUT_DIR, 'muscle_injuries_last_two_seasons.png'))
            plt.close()
    except Exception as e:
        print(f"Warning comparing seasons: {e}")

    # analyser les blessures de type 'ill'
    mask_ill = inj_df['injury_type_clean'].str.contains('ill')
    ill_df = inj_df[mask_ill]
    print(f"Nombre enregistrements 'ill': {len(ill_df)}")
    if not ill_df.empty:
        ill_counts = ill_df['injury_type_clean'].value_counts().head(10)
        ill_counts.plot(kind='bar', title="Top 'ill' injuries")
        plt.tight_layout()
        plt.savefig(os.path.join(OUTPUT_DIR, 'ill_injuries_bar.png'))
        plt.close()

    # Analyse recovery time: distribution
    plt.figure(figsize=(8, 5))
    sns.histplot(inj_df['time_out_parsed_days'].dropna(), bins=50)
    plt.title('Distribution du temps de récupération (jours)')
    plt.savefig(os.path.join(OUTPUT_DIR, 'recovery_time_hist.png'))
    plt.close()

    # Nouveau dataframe en éliminant sans date de récupération
    inj_with_recovery = inj_df[inj_df['time_out_parsed_days'].notna()].copy()
    inj_with_recovery.to_csv(os.path.join(OUTPUT_DIR, 'injuries_with_recovery.csv'), index=False)

    # Graphe recovery pour ankle, hamstring, ligament croise
    def plot_recovery_for(keyword, fname):
        mask = inj_with_recovery['injury_type_clean'].str.contains(keyword)
        sub = inj_with_recovery[mask]
        if sub.empty:
            print(f"Aucune donnée de recovery pour {keyword}")
            return
        plt.figure(figsize=(8, 5))
        sns.boxplot(x='injury_type', y='time_out_parsed_days', data=sub)
        plt.xticks(rotation=45)
        plt.title(f'Recovery time (days) for injuries matching "{keyword}"')
        plt.tight_layout()
        plt.savefig(os.path.join(OUTPUT_DIR, fname))
        plt.close()

    plot_recovery_for('ankle', 'recovery_ankle.png')
    plot_recovery_for('hamstring', 'recovery_hamstring.png')
    # ligament croise (ligament croisé) - match 'ligament' or 'crois'
    plot_recovery_for('ligament|crois', 'recovery_ligament_croise.png')

    # Occurrence de ligament croisé chez joueurs age >25 vs <=25
    acl_mask = inj_df['injury_type_clean'].str.contains('ligament|crois|acl')
    acl = inj_df[acl_mask].copy()
    if not acl.empty:
        # merge age
        acl = acl.merge(df[['id', 'age']], on='id', how='left')
        acl['age_group'] = acl['age'].apply(lambda x: '+25' if pd.notna(x) and x > 25 else ('<=25' if pd.notna(x) else 'unknown'))
        occ = acl.groupby('age_group').size()
        occ.plot(kind='bar', title='Occurrence ligament croisé par groupe d\'âge')
        plt.tight_layout()
        plt.savefig(os.path.join(OUTPUT_DIR, 'acl_occurrence_by_agegroup.png'))
        plt.close()

        # recovery median by age group
        rec = acl.groupby('age_group')['time_out_parsed_days'].median().dropna()
        rec.plot(kind='bar', title='Median recovery days (ACL) by age group')
        plt.tight_layout()
        plt.savefig(os.path.join(OUTPUT_DIR, 'acl_recovery_by_agegroup.png'))
        plt.close()

    # Top 5 blessures avec la plus longue période moyenne de rétablissement
    mean_recovery_by_type = inj_with_recovery.groupby('injury_type_clean')['time_out_parsed_days'].mean().dropna()
    top5 = mean_recovery_by_type.sort_values(ascending=False).head(5)
    print('\nTop 5 blessures prenant le plus de temps (jours en moyenne):')
    print(top5)
    top5.plot(kind='bar', title='Top 5 injuries by mean recovery days')
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, 'top5_longest_recovery.png'))
    plt.close()

    # Relation BMI vs nb blessures et BMI vs recovery
    # nombre blessures par joueur (déjà calculé)
    inj_count_age = injuries_per_player.merge(df[['id', 'bmi']], on='id', how='left')
    plt.figure(figsize=(8, 5))
    sns.scatterplot(data=inj_count_age, x='bmi', y='inj_count', alpha=0.6)
    plt.title('Nombre de blessures vs BMI')
    plt.savefig(os.path.join(OUTPUT_DIR, 'injuries_vs_bmi.png'))
    plt.close()

    # recovery vs bmi: merge recovery per injury with player bmi
    rec_bmi = inj_with_recovery.merge(df[['id', 'bmi']], on='id', how='left')
    plt.figure(figsize=(8, 5))
    sns.scatterplot(data=rec_bmi, x='bmi', y='time_out_parsed_days', alpha=0.4)
    plt.title('Recovery days vs BMI (injuries with recovery info)')
    plt.savefig(os.path.join(OUTPUT_DIR, 'recovery_vs_bmi.png'))
    plt.close()

    # Analyse richesse club vs fréquence blessures et recovery
    # injuries per club per player
    inj_per_club = inj_df.groupby('club').size().rename('inj_count').reset_index()
    club_vals = df[['club', 'club_value_eur']].drop_duplicates(subset=['club'])
    club_stats = inj_per_club.merge(club_vals, on='club', how='left')
    plt.figure(figsize=(8, 5))
    sns.scatterplot(data=club_stats, x='club_value_eur', y='inj_count')
    plt.xscale('log')
    plt.title('Injuries count per club vs club value (log scale)')
    plt.savefig(os.path.join(OUTPUT_DIR, 'club_value_vs_injuries.png'))
    plt.close()

    # recovery time vs club value (median)
    rec_club = inj_with_recovery.groupby('club')['time_out_parsed_days'].median().reset_index()
    rec_club = rec_club.merge(club_vals, on='club', how='left')
    plt.figure(figsize=(8, 5))
    sns.scatterplot(data=rec_club, x='club_value_eur', y='time_out_parsed_days')
    plt.xscale('log')
    plt.title('Median recovery days per club vs club value (log scale)')
    plt.savefig(os.path.join(OUTPUT_DIR, 'club_value_vs_recovery.png'))
    plt.close()

    # Sauvegarde dataset nettoyé
    df.to_csv(os.path.join(OUTPUT_DIR, 'players_dataset_cleaned.csv'), index=False, encoding='utf-8-sig')
    print(f"Cleaned dataset saved to {os.path.join(OUTPUT_DIR, 'players_dataset_cleaned.csv')}")


if __name__ == '__main__':
    main()
