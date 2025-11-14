"""
================================================================================
EXPLORATORY DATA ANALYSIS (EDA) - FOOTBALL PLAYER INJURY DATASET
================================================================================

Description:
    This script performs a comprehensive exploratory data analysis on football
    player injury data loaded from 'Final-player.txt'. It includes:
    - Data loading and cleaning
    - Injury type analysis
    - Age and recovery time correlations
    - BMI analysis
    - Club wealth impact analysis
    - Data visualization with matplotlib and seaborn

Author: Data Analysis Team
Date: November 2025
================================================================================
"""

import ast
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime
import os
import warnings

# Suppress warnings for cleaner output
warnings.filterwarnings('ignore')

# Configure output directories
OUTPUT_DIR = 'outputs'
if not os.path.exists(OUTPUT_DIR):
    os.makedirs(OUTPUT_DIR)

# Configure visualization style
sns.set_style("whitegrid")
plt.rcParams['figure.figsize'] = (12, 6)
plt.rcParams['font.size'] = 9


# ============================================================================
# SECTION 1: DATA LOADING AND CLEANING FUNCTIONS
# ============================================================================

def load_player_data(filepath):
    """
    Load player data from Final-player.txt file.
    
    Parameters:
        filepath (str): Path to the data file
        
    Returns:
        list: List of tuples containing player data
    """
    print(f"[LOG] Loading data from {filepath}...")
    try:
        with open(filepath, 'r', encoding='utf-8') as f:
            content = f.read()
        # Convert string representation to Python list
        data = ast.literal_eval(content)
        print(f"[LOG] Loaded {len(data)} player records successfully.")
        return data
    except Exception as e:
        print(f"[ERROR] Failed to load data: {e}")
        return []


def parse_club_value(club_value_str):
    """
    Parse club value string (e.g., "1,14 Bill. €") to numeric value.
    
    Parameters:
        club_value_str (str): Club value string with currency notation
        
    Returns:
        float: Numeric value in millions or billions
    """
    try:
        if not club_value_str or club_value_str == '-':
            return None
        
        # Clean the string
        value_str = club_value_str.replace('.', '').replace(',', '.').strip()
        
        # Extract number
        number = float(''.join(c for c in value_str if c.isdigit() or c == '.'))
        
        # Check if it's in billions or millions
        if 'Bill' in club_value_str:
            return number * 1000  # Convert billions to millions
        else:
            return number
    except:
        return None


def parse_height(height_str):
    """
    Parse height string (e.g., "1,88 ") to numeric value in meters.
    
    Parameters:
        height_str (str): Height string with comma as decimal separator
        
    Returns:
        float: Height in meters
    """
    try:
        if not height_str or height_str == '-':
            return None
        height_clean = height_str.replace(',', '.').replace('\xa0', '').strip()
        return float(height_clean)
    except:
        return None


def parse_weight(weight_str):
    """
    Parse weight string to numeric value in kg.
    
    Parameters:
        weight_str (str): Weight string
        
    Returns:
        float: Weight in kilograms
    """
    try:
        if not weight_str or weight_str == '-':
            return None
        weight_clean = str(weight_str).strip()
        return float(weight_clean)
    except:
        return None


def parse_birth_to_age(birth_date_str):
    """
    Convert birth date string to age.
    
    Parameters:
        birth_date_str (str): Birth date in format 'YYYY-MM-DD'
        
    Returns:
        int: Age in years
    """
    try:
        if not birth_date_str or birth_date_str == '-':
            return None
        birth = datetime.strptime(birth_date_str, '%Y-%m-%d')
        today = datetime.now()
        age = today.year - birth.year - ((today.month, today.day) < (birth.month, birth.day))
        return age
    except:
        return None


def parse_recovery_time(recovery_str):
    """
    Parse recovery time string to numeric value in days.
    
    Parameters:
        recovery_str (str): Recovery time string
        
    Returns:
        int: Recovery time in days
    """
    try:
        if not recovery_str or recovery_str == '-':
            return None
        recovery_clean = str(recovery_str).strip()
        return int(recovery_clean)
    except:
        return None


def flatten_injuries(df_input):
    """
    Flatten injury data: convert (player → list of injuries) to (player, injury) rows.
    
    Parameters:
        df_input (pd.DataFrame): Input dataframe with 'injuries' column containing lists
        
    Returns:
        pd.DataFrame: Flattened dataframe with one row per injury
    """
    print("[LOG] Flattening injury data...")
    rows = []
    
    for idx, row in df_input.iterrows():
        injuries = row['injuries']
        if isinstance(injuries, list) and len(injuries) > 0:
            for injury in injuries:
                try:
                    season, injury_type, recovery_days = injury[0], injury[1], injury[2]
                    new_row = row.copy()
                    new_row['season'] = season
                    new_row['injury_type'] = injury_type
                    new_row['recovery_days'] = parse_recovery_time(recovery_days)
                    rows.append(new_row)
                except:
                    continue
    
    if rows:
        df_flat = pd.DataFrame(rows)
        print(f"[LOG] Flattened to {len(df_flat)} injury records.")
        return df_flat
    else:
        print("[WARN] No injuries found after flattening.")
        return pd.DataFrame()


def create_player_dataframe(player_data):
    """
    Convert raw player data tuples to pandas DataFrame.
    
    Parameters:
        player_data (list): List of player tuples from the file
        
    Returns:
        pd.DataFrame: Structured player dataframe
    """
    print("[LOG] Creating player dataframe...")
    rows = []
    
    for player in player_data:
        try:
            player_id, name, club, club_value, birth, weight, height, country, \
                role, foot, transfers, injuries = player
            
            # Calculate BMI if we have weight and height
            w = parse_weight(weight)
            h = parse_height(height)
            bmi = None
            if w and h and h > 0:
                bmi = w / (h ** 2)
            
            row = {
                'player_id': player_id,
                'name': name,
                'club': club,
                'club_value': parse_club_value(club_value),
                'birth_date': birth,
                'age': parse_birth_to_age(birth),
                'weight': w,
                'height': h,
                'bmi': bmi,
                'country': country,
                'role': role,
                'foot': foot,
                'transfers': transfers if isinstance(transfers, list) else [],
                'injuries': injuries if isinstance(injuries, list) else []
            }
            rows.append(row)
        except Exception as e:
            print(f"[WARN] Skipping player: {e}")
            continue
    
    df = pd.DataFrame(rows)
    print(f"[LOG] Created dataframe with {len(df)} players.")
    return df


# ============================================================================
# SECTION 2: DATA CLEANING FUNCTIONS
# ============================================================================

def clean_data(df):
    """
    Clean and validate the dataframe.
    
    Parameters:
        df (pd.DataFrame): Input dataframe
        
    Returns:
        pd.DataFrame: Cleaned dataframe
    """
    print("\n[LOG] Starting data cleaning...")
    
    initial_rows = len(df)
    
    # Remove rows with missing critical fields
    df = df.dropna(subset=['name', 'club'])
    print(f"[LOG] Removed {initial_rows - len(df)} rows with missing critical fields.")
    
    # Clean column values
    df['club'] = df['club'].str.strip()
    df['name'] = df['name'].str.strip()
    
    # Remove duplicates based on player_id
    df = df.drop_duplicates(subset=['player_id'], keep='first')
    print(f"[LOG] Removed duplicate player records.")
    
    # Validate numeric fields
    df = df[df['age'].notna() | (df['age'] > 0) | (df['age'] < 100)]
    
    print(f"[LOG] Data cleaning completed. Final dataset: {len(df)} players.")
    return df


# ============================================================================
# SECTION 3: ANALYSIS FUNCTIONS
# ============================================================================

def analyze_injury_types(df_injuries):
    """
    Analyze distribution of injury types.
    
    Parameters:
        df_injuries (pd.DataFrame): Injuries dataframe
    """
    if len(df_injuries) == 0:
        print("[WARN] No injury data to analyze.")
        return
    
    print("\n[ANALYSIS] Analyzing injury types...")
    
    # Get top 10 injury types
    injury_counts = df_injuries['injury_type'].value_counts().head(10)
    
    print("\nTop 10 Injury Types:")
    print(injury_counts)
    
    # Visualization: Pie chart
    plt.figure(figsize=(10, 8))
    plt.pie(injury_counts, labels=injury_counts.index, autopct='%1.1f%%')
    plt.title('Top 10 Injury Types Distribution')
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, '01_injury_types_pie.png'), dpi=300, bbox_inches='tight')
    plt.close()
    print("[SAVED] 01_injury_types_pie.png")


def analyze_age_vs_injuries(df_players, df_injuries):
    """
    Analyze correlation between player age and injury count.
    
    Parameters:
        df_players (pd.DataFrame): Players dataframe
        df_injuries (pd.DataFrame): Injuries dataframe
    """
    if len(df_injuries) == 0:
        print("[WARN] No injury data to analyze.")
        return
    
    print("\n[ANALYSIS] Analyzing age vs. injury count...")
    
    # Count injuries per player
    injury_counts = df_injuries.groupby('player_id').size().reset_index(name='injury_count')
    
    # Merge with player data
    df_age_injury = df_players[['player_id', 'age']].merge(injury_counts, on='player_id')
    df_age_injury = df_age_injury.dropna(subset=['age'])
    
    # Calculate correlation
    correlation = df_age_injury['age'].corr(df_age_injury['injury_count'])
    print(f"Correlation (Age vs Injury Count): {correlation:.3f}")
    
    # Visualization: Scatter plot
    plt.figure(figsize=(10, 6))
    plt.scatter(df_age_injury['age'], df_age_injury['injury_count'], alpha=0.5, s=50)
    plt.xlabel('Age (years)')
    plt.ylabel('Number of Injuries')
    plt.title(f'Age vs. Injury Count (Correlation: {correlation:.3f})')
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, '02_age_vs_injuries.png'), dpi=300, bbox_inches='tight')
    plt.close()
    print("[SAVED] 02_age_vs_injuries.png")


def analyze_muscle_injuries(df_injuries):
    """
    Analyze muscle-related injuries (hamstring, muscle) by season.
    
    Parameters:
        df_injuries (pd.DataFrame): Injuries dataframe
    """
    if len(df_injuries) == 0:
        print("[WARN] No injury data to analyze.")
        return
    
    print("\n[ANALYSIS] Analyzing muscle-related injuries...")
    
    # Filter muscle injuries
    muscle_keywords = ['hamstring', 'muscle', 'calf', 'thigh', 'adductor']
    mask = df_injuries['injury_type'].str.lower().str.contains('|'.join(muscle_keywords), na=False)
    df_muscle = df_injuries[mask]
    
    print(f"Found {len(df_muscle)} muscle-related injuries.")
    
    # Count by season (last 2 seasons)
    if len(df_muscle) > 0:
        season_counts = df_muscle['season'].value_counts().head(2)
        
        plt.figure(figsize=(10, 6))
        season_counts.plot(kind='bar', color='steelblue')
        plt.title('Muscle-Related Injuries (Last 2 Seasons)')
        plt.xlabel('Season')
        plt.ylabel('Count')
        plt.xticks(rotation=45)
        plt.tight_layout()
        plt.savefig(os.path.join(OUTPUT_DIR, '03_muscle_injuries_seasons.png'), dpi=300, bbox_inches='tight')
        plt.close()
        print("[SAVED] 03_muscle_injuries_seasons.png")


def analyze_illness_injuries(df_injuries):
    """
    Analyze illness-type injuries.
    
    Parameters:
        df_injuries (pd.DataFrame): Injuries dataframe
    """
    if len(df_injuries) == 0:
        print("[WARN] No injury data to analyze.")
        return
    
    print("\n[ANALYSIS] Analyzing illness-related injuries...")
    
    # Filter illness injuries
    illness_keywords = ['ill', 'flu', 'fever', 'virus', 'infection', 'influenza', 'cold']
    mask = df_injuries['injury_type'].str.lower().str.contains('|'.join(illness_keywords), na=False)
    df_illness = df_injuries[mask]
    
    print(f"Found {len(df_illness)} illness-related injuries.")
    
    if len(df_illness) > 0:
        illness_types = df_illness['injury_type'].value_counts().head(10)
        
        plt.figure(figsize=(10, 6))
        illness_types.plot(kind='barh', color='coral')
        plt.title('Top Illness-Related Injuries')
        plt.xlabel('Count')
        plt.tight_layout()
        plt.savefig(os.path.join(OUTPUT_DIR, '04_illness_injuries.png'), dpi=300, bbox_inches='tight')
        plt.close()
        print("[SAVED] 04_illness_injuries.png")


def analyze_recovery_time(df_injuries):
    """
    Analyze recovery time distribution.
    
    Parameters:
        df_injuries (pd.DataFrame): Injuries dataframe
    """
    if len(df_injuries) == 0:
        print("[WARN] No injury data to analyze.")
        return
    
    print("\n[ANALYSIS] Analyzing recovery time distribution...")
    
    df_recovery = df_injuries.dropna(subset=['recovery_days'])
    df_recovery = df_recovery[df_recovery['recovery_days'] > 0]
    
    print(f"\nRecovery Time Statistics:")
    print(f"  Mean: {df_recovery['recovery_days'].mean():.1f} days")
    print(f"  Median: {df_recovery['recovery_days'].median():.1f} days")
    print(f"  Std Dev: {df_recovery['recovery_days'].std():.1f} days")
    print(f"  Min: {df_recovery['recovery_days'].min():.0f} days")
    print(f"  Max: {df_recovery['recovery_days'].max():.0f} days")
    
    # Visualization: Histogram
    plt.figure(figsize=(10, 6))
    plt.hist(df_recovery['recovery_days'], bins=50, color='green', alpha=0.7, edgecolor='black')
    plt.xlabel('Recovery Time (days)')
    plt.ylabel('Frequency')
    plt.title('Distribution of Injury Recovery Time')
    plt.grid(True, alpha=0.3, axis='y')
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, '05_recovery_time_histogram.png'), dpi=300, bbox_inches='tight')
    plt.close()
    print("[SAVED] 05_recovery_time_histogram.png")


def analyze_recovery_by_injury_type(df_injuries):
    """
    Analyze recovery time for specific injury types (ankle, hamstring, ACL).
    
    Parameters:
        df_injuries (pd.DataFrame): Injuries dataframe
    """
    if len(df_injuries) == 0:
        print("[WARN] No injury data to analyze.")
        return
    
    print("\n[ANALYSIS] Analyzing recovery by injury type...")
    
    injury_types = ['ankle', 'hamstring', 'cruciate', 'ligament croisé']
    
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    axes = axes.flatten()
    
    for idx, injury_type in enumerate(injury_types):
        mask = df_injuries['injury_type'].str.lower().str.contains(injury_type, na=False)
        df_subset = df_injuries[mask].dropna(subset=['recovery_days'])
        df_subset = df_subset[df_subset['recovery_days'] > 0]
        
        if len(df_subset) > 0:
            axes[idx].boxplot(df_subset['recovery_days'])
            axes[idx].set_title(f'{injury_type.upper()} Recovery Time')
            axes[idx].set_ylabel('Days')
            print(f"  {injury_type}: {len(df_subset)} cases, Median: {df_subset['recovery_days'].median():.0f} days")
    
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, '06_recovery_by_injury_type.png'), dpi=300, bbox_inches='tight')
    plt.close()
    print("[SAVED] 06_recovery_by_injury_type.png")


def analyze_bmi_impact(df_players, df_injuries):
    """
    Analyze BMI correlation with injuries.
    
    Parameters:
        df_players (pd.DataFrame): Players dataframe
        df_injuries (pd.DataFrame): Injuries dataframe
    """
    if len(df_injuries) == 0:
        print("[WARN] No injury data to analyze.")
        return
    
    print("\n[ANALYSIS] Analyzing BMI impact on injuries...")
    
    # Count injuries per player
    injury_counts = df_injuries.groupby('player_id').size().reset_index(name='injury_count')
    
    # Merge with player data
    df_bmi_injury = df_players[['player_id', 'bmi']].merge(injury_counts, on='player_id')
    df_bmi_injury = df_bmi_injury.dropna(subset=['bmi', 'injury_count'])
    
    if len(df_bmi_injury) > 0:
        correlation = df_bmi_injury['bmi'].corr(df_bmi_injury['injury_count'])
        print(f"  Correlation (BMI vs Injury Count): {correlation:.3f}")
        
        # Visualization
        plt.figure(figsize=(10, 6))
        plt.scatter(df_bmi_injury['bmi'], df_bmi_injury['injury_count'], alpha=0.5, s=50)
        plt.xlabel('BMI')
        plt.ylabel('Number of Injuries')
        plt.title(f'BMI vs. Injury Count (Correlation: {correlation:.3f})')
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.savefig(os.path.join(OUTPUT_DIR, '07_bmi_vs_injuries.png'), dpi=300, bbox_inches='tight')
        plt.close()
        print("[SAVED] 07_bmi_vs_injuries.png")


def analyze_club_wealth_impact(df_players, df_injuries):
    """
    Analyze correlation between club wealth and injury frequency.
    
    Parameters:
        df_players (pd.DataFrame): Players dataframe
        df_injuries (pd.DataFrame): Injuries dataframe
    """
    if len(df_injuries) == 0 or 'club_value' not in df_players.columns:
        print("[WARN] No injury data or club value data to analyze.")
        return
    
    print("\n[ANALYSIS] Analyzing club wealth impact...")
    
    # Count injuries per player
    injury_counts = df_injuries.groupby('player_id').size().reset_index(name='injury_count')
    
    # Merge with player data
    df_wealth = df_players[['player_id', 'club_value']].merge(injury_counts, on='player_id')
    df_wealth = df_wealth.dropna(subset=['club_value', 'injury_count'])
    
    if len(df_wealth) > 0:
        correlation = df_wealth['club_value'].corr(df_wealth['injury_count'])
        print(f"  Correlation (Club Value vs Injury Count): {correlation:.3f}")
        
        # Visualization (log scale)
        plt.figure(figsize=(10, 6))
        plt.scatter(df_wealth['club_value'], df_wealth['injury_count'], alpha=0.5, s=50)
        plt.xscale('log')
        plt.xlabel('Club Value (Million €, log scale)')
        plt.ylabel('Number of Injuries')
        plt.title(f'Club Wealth vs. Injury Count (Correlation: {correlation:.3f})')
        plt.grid(True, alpha=0.3, which='both')
        plt.tight_layout()
        plt.savefig(os.path.join(OUTPUT_DIR, '08_club_wealth_vs_injuries.png'), dpi=300, bbox_inches='tight')
        plt.close()
        print("[SAVED] 08_club_wealth_vs_injuries.png")


def export_cleaned_data(df_players, df_injuries):
    """
    Export cleaned datasets to CSV files.
    
    Parameters:
        df_players (pd.DataFrame): Players dataframe
        df_injuries (pd.DataFrame): Injuries dataframe
    """
    print("\n[LOG] Exporting cleaned datasets...")
    
    # Export players
    players_file = os.path.join(OUTPUT_DIR, 'players_cleaned.csv')
    df_players.to_csv(players_file, index=False, encoding='utf-8-sig')
    print(f"[SAVED] {players_file}")
    
    # Export injuries
    if len(df_injuries) > 0:
        injuries_file = os.path.join(OUTPUT_DIR, 'injuries_with_recovery.csv')
        df_injuries.to_csv(injuries_file, index=False, encoding='utf-8-sig')
        print(f"[SAVED] {injuries_file}")


# ============================================================================
# SECTION 4: MAIN EXECUTION
# ============================================================================

def main():
    """
    Main execution function: orchestrate data loading, cleaning, and analysis.
    """
    print("=" * 80)
    print("FOOTBALL PLAYER INJURY DATASET - EXPLORATORY DATA ANALYSIS")
    print("=" * 80)
    
    # Step 1: Load data
    player_data = load_player_data('Final-player.txt')
    if not player_data:
        print("[ERROR] No data loaded. Exiting.")
        return
    
    # Step 2: Create dataframe
    df_players = create_player_dataframe(player_data)
    if len(df_players) == 0:
        print("[ERROR] Failed to create player dataframe. Exiting.")
        return
    
    # Step 3: Clean data
    df_players = clean_data(df_players)
    
    # Step 4: Flatten injuries
    df_injuries = flatten_injuries(df_players)
    
    # Step 5: Run analyses
    print("\n" + "=" * 80)
    print("RUNNING ANALYSES")
    print("=" * 80)
    
    analyze_injury_types(df_injuries)
    analyze_age_vs_injuries(df_players, df_injuries)
    analyze_muscle_injuries(df_injuries)
    analyze_illness_injuries(df_injuries)
    analyze_recovery_time(df_injuries)
    analyze_recovery_by_injury_type(df_injuries)
    analyze_bmi_impact(df_players, df_injuries)
    analyze_club_wealth_impact(df_players, df_injuries)
    
    # Step 6: Export cleaned data
    export_cleaned_data(df_players, df_injuries)
    
    # Summary statistics
    print("\n" + "=" * 80)
    print("SUMMARY STATISTICS")
    print("=" * 80)
    print(f"\nTotal Players Analyzed: {len(df_players)}")
    print(f"Total Injury Records: {len(df_injuries)}")
    if len(df_injuries) > 0:
        print(f"Average Injuries per Player: {len(df_injuries) / len(df_players):.2f}")
    
    print("\n" + "=" * 80)
    print("ANALYSIS COMPLETED SUCCESSFULLY!")
    print(f"All outputs saved to: {os.path.abspath(OUTPUT_DIR)}")
    print("=" * 80)


if __name__ == "__main__":
    main()


