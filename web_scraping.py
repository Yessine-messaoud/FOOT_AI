"""
Web Scraping Script for Football Player Data and Injuries Dataset
This script scrapes player data from Transfermarkt and L'Équipe websites
to build a comprehensive dataset containing player information and injury records.
"""

import re
import requests
from bs4 import BeautifulSoup as bs
import pandas as pd
import difflib

# ============================================================================
# PART 1: SCRAPING PLAYER DATA FROM TRANSFERMARKT
# ============================================================================

# Configuration headers for HTTP requests
headers = {
    'User-Agent': 'Mozilla/5.0 (Macintosh; Intel Mac OS X 10_11_6) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/61.0.3163.100 Safari/537.36'
}

# List of league codes to scrape (GB1=Premier League, FR1=Ligue 1, L1=La Liga, IT1=Serie A, ES1=LaLiga)
league = ['GB1', 'FR1', 'L1', 'IT1', 'ES1']
league_page = "https://www.transfermarkt.com/jumplist/startseite/wettbewerb/"

# ============================================================================
# Function: Extract club information from HTML table row
# Returns: tuple (club_link, club_name, club_value)
# ============================================================================
def get_club_details(tr_tag):
    """Extract club details (link, name, value) from a table row element."""
    try:
        # Find all links with class "vereinprofil_tooltip" - sometimes there are 0, 1, or 2+
        club_links = tr_tag.find_all('a', class_="vereinprofil_tooltip")
        
        # Handle different cases: try index 1, then 0, then return None
        if len(club_links) > 1:
            club = club_links[1]
        elif len(club_links) == 1:
            club = club_links[0]
        else:
            # No club link found - skip this row
            return None
        
        club_link = club.get('href', '')
        club_name = club.get_text(strip=True)
        
        # Get club value
        club_value_elements = tr_tag.find_all('td', class_="rechts show-for-small show-for-pad nowrap")
        club_value = club_value_elements[0].get_text(strip=True) if club_value_elements else "N/A"
        
        # Only return if we have valid data
        if club_link and club_name:
            return (club_link, club_name, club_value)
        else:
            return None
    except Exception as e:
        # Log the error and return None to skip this row
        print(f"Warning: Could not parse club details: {e}")
        return None


# ============================================================================
# STEP 1: Scrape all clubs from selected leagues
# ============================================================================
clubs_list = []
for league_id in league:
    page = requests.get(league_page + league_id, headers=headers)
    soup = bs(page.content, 'html.parser')
    tbody_container = soup.find_all('tbody')[1]
    tr_container = tbody_container.find_all('tr')
    for tr_tag in tr_container:
        club_details = get_club_details(tr_tag)
        if club_details is not None:
            clubs_list.append(club_details)
print('All the clubs were uploaded')

# ============================================================================
# Function: Extract player information from club page
# Returns: tuple (player_id, player_link, player_name, club_name, club_value)
# ============================================================================
def get_players_club(player, club_name, club_value):
    """Extract player details (id, link, name) from a player element."""
    try:
        player_id = player.get('id', '')
        player_link = player.get('href', '')
        player_name = player.get_text(strip=True)
        
        if player_id and player_link and player_name:
            return (player_id, player_link, player_name, club_name, club_value)
        else:
            return None
    except Exception as e:
        print(f"Warning: Could not parse player details: {e}")
        return None


# ============================================================================
# STEP 2: Scrape all players from each club
# ============================================================================
url_site = "https://www.transfermarkt.com"
player_list = []
for club_link, club_name, club_value in clubs_list:
    page = requests.get(url_site + club_link, headers=headers)
    soup = bs(page.content, 'html.parser')
    tbody_container = soup.find_all('tbody')[1]
    players_details = tbody_container.find_all('a', class_="spielprofil_tooltip")
    for player in players_details[::2]:  # Every second player to avoid duplicates
        player_data = get_players_club(player, club_name, club_value)
        if player_data is not None:
            player_list.append(player_data)
print('All the players were uploaded')

# ============================================================================
# Function: Extract detailed player profile information
# Returns: tuple (id, name, club, club_value, birth, height, country, role, foot, player_name_link, transfer_list)
# ============================================================================
def get_profil_detail(soup, player_id, player_name, club_name, club_value, player_link):
    """
    Extract comprehensive player profile details including:
    - Birth date, height, country, position, foot preference
    - Transfer history
    """
    try:
        tables = soup.find_all('table', class_="auflistung")
        if not tables:
            return None
        
        table_container = tables[0]
        td_container = table_container.find_all('td')
        
        if not td_container or len(td_container) < 8:
            return None
        
        # Parse birth date, height, country, role, and foot - handle different table structures
        try:
            if td_container[1].find('a') is None:
                birth_link = td_container[0].find('a')
                birth = birth_link['href'].split("/")[-1] if birth_link else "N/A"
                height = td_container[3].get_text().split("m")[0] if "m" in td_container[3].get_text() else "N/A"
                country_img = td_container[4].find('img')
                country = country_img['title'] if country_img else "N/A"
                role = td_container[5].get_text().strip()
                foot = td_container[6].get_text().strip()
            else:
                birth_link = td_container[1].find('a')
                birth = birth_link['href'].split("/")[-1] if birth_link else "N/A"
                height = td_container[4].get_text().split("m")[0] if "m" in td_container[4].get_text() else "N/A"
                country_img = td_container[5].find('img')
                country = country_img['title'] if country_img else "N/A"
                role = td_container[6].get_text().strip()
                foot = td_container[7].get_text().strip()
        except (IndexError, AttributeError, KeyError) as e:
            print(f"Warning: Could not parse player profile details: {e}")
            return None
        
        # Extract transfer history
        transfer_list = []
        try:
            tbody_containers = soup.find_all('tbody')
            if tbody_containers:
                tr_transfer_container = tbody_containers[0].find_all('tr', class_="zeile-transfer")
                for tr_transfer_tag in tr_transfer_container:
                    td_transfer_container = tr_transfer_tag.find_all("td")
                    if len(td_transfer_container) >= 10:
                        transfer_from = td_transfer_container[5].get_text(strip=True)
                        transfer_to = td_transfer_container[9].get_text(strip=True)
                        transfer_season = td_transfer_container[0].get_text(strip=True)
                        transfer_date = td_transfer_container[1].get_text(strip=True)
                        transfer_list.append((transfer_from, transfer_to, transfer_season, transfer_date))
        except (IndexError, AttributeError) as e:
            print(f"Warning: Could not parse transfer history: {e}")
        
        player_name_link = player_link.split("/")[1] if "/" in player_link else "N/A"
        return (player_id, player_name, club_name, club_value, birth, height, country, role, foot, player_name_link, transfer_list)
    
    except Exception as e:
        print(f"Error in get_profil_detail: {e}")
        return None


# ============================================================================
# STEP 3: Scrape detailed player profiles
# ============================================================================
player_details = []
i = 0
for player_id, player_link, player_name, club_name, club_value in player_list:
    i += 1
    if i % 500 == 0:
        print(f"Processing player {i}...")
    try:
        page = requests.get(url_site + player_link, headers=headers)
        soup = bs(page.content, 'html.parser')
        profile = get_profil_detail(soup, player_id, player_name, club_name, club_value, player_link)
        if profile is not None:
            player_details.append(profile)
    except Exception as e:
        # If scraping fails, store basic info with None values for missing data
        player_details.append((player_id, player_name, club_name, club_value, None, None, None, None, None, player_link.split("/")[1], []))
        continue
print("All player details uploaded")

# ============================================================================
# PART 2: SCRAPING PLAYER INJURIES DATA FROM TRANSFERMARKT
# ============================================================================

# ============================================================================
# Function: Extract injury history from player page
# Returns: list of tuples (season, injury_type, time_out)
# ============================================================================
def get_injuries_details(soup):
    """
    Extract injury records from the player's injury history page.
    Returns a list of injuries with season, type, and time out period.
    """
    try:
        tbody_containers = soup.find_all('tbody')
        if not tbody_containers:
            return []
        
        tr_container = tbody_containers[0].find_all('tr')
        injuries_list = []
        for tr_tag in tr_container:
            try:
                tds = tr_tag.find_all('td')
                if len(tds) >= 5:
                    season = tds[0].get_text(strip=True)
                    injury = tds[1].get_text(strip=True)
                    time_out = tds[4].get_text(strip=True).split()[0] if tds[4].get_text(strip=True) else "N/A"
                    injuries_list.append((season, injury, time_out))
            except (IndexError, AttributeError):
                continue
        return injuries_list
    except Exception as e:
        print(f"Warning: Could not parse injuries: {e}")
        return []


# ============================================================================
# STEP 4: Scrape injuries for each player
# ============================================================================
final_player_list = []
for player_id, player_name, club_name, club_value, birth, height, country, role, foot, name_link, transfer_list in player_details:
    try:
        page = requests.get(
            f"https://www.transfermarkt.com/{name_link}/verletzungen/spieler/{player_id}",
            headers=headers
        )
        soup = bs(page.content, 'html.parser')
        injuries = get_injuries_details(soup)
        final_player_list.append((player_id, player_name, club_name, club_value, birth, height, country, role, foot, transfer_list, injuries))
    except Exception as e:
        # If no injury data found, store empty list
        final_player_list.append((player_id, player_name, club_name, club_value, birth, height, country, role, foot, transfer_list, []))
        continue
print("All player injuries details uploaded")
print("Transfermarkt scraping completed")

# ============================================================================
# PART 3: SCRAPING PLAYER DATA FROM L'ÉQUIPE (for additional weight information)
# ============================================================================

# ============================================================================
# Function: Extract club information from L'Équipe page
# Returns: tuple (club_link, club_name)
# ============================================================================
def get_list_club_lequipe(h2_tag, league_id):
    """Extract club details (link, name) from L'Équipe page with handling for different structures."""
    try:
        if league_id == 'EQ_D1':
            links = h2_tag.find_all('a')
            if len(links) > 1:
                club = links[1]
            elif len(links) == 1:
                club = links[0]
            else:
                return None
        else:
            club = h2_tag.find('a')
            if club is None:
                return None
        
        club_link = club.get('href', '')
        club_name = club.get('title', '')
        
        if club_link and club_name:
            return (club_link, club_name)
        else:
            return None
    except Exception as e:
        print(f"Warning: Could not parse L'Équipe club: {e}")
        return None


# ============================================================================
# STEP 5: Scrape all clubs from L'Équipe
# ============================================================================
lequipe_league = ['EQ_ANG', 'EQ_D1', 'EQ_ALL', 'EQ_ITA', 'EQ_ESP']
lequipe_league_page = "https://www.lequipe.fr/Football/"
clubs_list_lequipe = []
for league_id in lequipe_league:
    print(f"Scraping clubs from {league_id}...")
    page = requests.get(lequipe_league_page + league_id + ".html", headers=headers)
    soup = bs(page.content, 'html.parser')
    tbody_container = soup.find_all('div', class_="listeclubs")[0]
    h2_container = tbody_container.find_all('h2')
    for h2_tag in h2_container:
            club_data = get_list_club_lequipe(h2_tag, league_id)
            if club_data is not None:
                clubs_list_lequipe.append(club_data)
print('All clubs from L\'Équipe were uploaded')


# ============================================================================
# STEP 6: Scrape all players from L'Équipe clubs
# ============================================================================
lequipe_url = "https://www.lequipe.fr"
player_list_lequipe = []
for club_link, club_name in clubs_list_lequipe:
    page = requests.get(lequipe_url + club_link, headers=headers)
    soup = bs(page.content, 'html.parser')
    # Some pages may not have the expected table index; guard against IndexError
    tables = soup.find_all('table')
    if len(tables) <= 4:
        # no expected players table found, skip this club
        continue
    tbody_container = tables[4]
    players_details = tbody_container.find_all('tr')
    for player in players_details[1:]:
        try:
            # find player anchor safely
            player_anchor = player.find('a')
            if player_anchor is None:
                continue
            player_name = player_anchor.get_text(strip=True)

            # get columns safely and extract weight if present
            tds = player.find_all('td')
            if len(tds) > 6:
                weight_text = tds[6].get_text(strip=True)
            else:
                weight_text = None

            player_list_lequipe.append((player_name, club_name, weight_text))
        except Exception as e:
            # skip problematic rows but log a short warning
            print(f"Warning: skipping a player row for club {club_name}: {e}")
            continue
print("All players from L'Équipe were uploaded")


# ============================================================================
# STEP 7: Create a mapping of clubs to players and their weights
# ============================================================================
club_to_player_map = {}
for player_name, club_name, player_weight in player_list_lequipe:
    if club_name in club_to_player_map:
        club_to_player_map[club_name][player_name] = player_weight
    else:
        club_to_player_map[club_name] = {}
        club_to_player_map[club_name][player_name] = player_weight

# Get list of L'Équipe clubs for fuzzy matching
lequipe_clubs = list(club_to_player_map.keys())
print(f"Found {len(lequipe_clubs)} clubs from L'Équipe")


# ============================================================================
# PART 4: MERGE TRANSFERMARKT AND L'ÉQUIPE DATA
# ============================================================================

# ============================================================================
# STEP 8: Match players from both sources and enrich with weight data
# Fuzzy matching is used to match club names and player names across platforms
# ============================================================================
final_player = []
for player_transfermarkt in final_player_list:
    try:
        # Find the best matching L'Équipe club name using fuzzy matching
        matched_lequipe_club = difflib.get_close_matches(
            player_transfermarkt[2],  # Transfermarkt club name
            lequipe_clubs,
            cutoff=0.1
        )[0]
        
        list_of_players_lequipe = list(club_to_player_map[matched_lequipe_club].keys())
        
        # Find the best matching player name using fuzzy matching
        matched_player_name = difflib.get_close_matches(
            player_transfermarkt[1][:15],  # First 15 chars of player name
            list_of_players_lequipe,
            cutoff=0.1
        )[0]
        
        # Get player weight from L'Équipe
        weight = club_to_player_map[matched_lequipe_club][matched_player_name]
        
        # Combine all player data with weight
        final_player.append((
            player_transfermarkt[0],  # player_id
            player_transfermarkt[1],  # name
            player_transfermarkt[2],  # club
            player_transfermarkt[3],  # club_value
            player_transfermarkt[4],  # birth
            weight,                    # weight (from L'Équipe)
            player_transfermarkt[5],  # height
            player_transfermarkt[6],  # country
            player_transfermarkt[7],  # role
            player_transfermarkt[8],  # foot
            player_transfermarkt[9],  # transfers
            player_transfermarkt[10]  # injuries
        ))
    except Exception as e:
        # If matching fails, add player without weight data
        final_player.append((
            player_transfermarkt[0],  # player_id
            player_transfermarkt[1],  # name
            player_transfermarkt[2],  # club
            player_transfermarkt[3],  # club_value
            player_transfermarkt[4],  # birth
            None,                      # weight (no match found)
            player_transfermarkt[5],  # height
            player_transfermarkt[6],  # country
            player_transfermarkt[7],  # role
            player_transfermarkt[8],  # foot
            player_transfermarkt[9],  # transfers
            player_transfermarkt[10]  # injuries
        ))
        continue
print("Data merging completed")

# ============================================================================
# PART 5: CREATE FINAL DATAFRAME WITH ALL PLAYER INFORMATION
# ============================================================================

# Convert list of tuples to pandas DataFrame
# ----- Diagnostics: print sizes and samples of key lists -------------------
try:
    print(f"DEBUG: len(clubs_list)={len(clubs_list)}")
except NameError:
    print("DEBUG: clubs_list not defined")
try:
    print(f"DEBUG: len(player_list)={len(player_list)}")
except NameError:
    print("DEBUG: player_list not defined")
try:
    print(f"DEBUG: len(player_details)={len(player_details)}")
except NameError:
    print("DEBUG: player_details not defined")
try:
    print(f"DEBUG: len(final_player_list)={len(final_player_list)}")
except NameError:
    print("DEBUG: final_player_list not defined")
try:
    print(f"DEBUG: len(player_list_lequipe)={len(player_list_lequipe)}")
except NameError:
    print("DEBUG: player_list_lequipe not defined")
    
    # show small samples if present
try:
    print('DEBUG sample clubs_list[:3]=', clubs_list[:3])
except Exception:
    pass
try:
    print('DEBUG sample player_list[:3]=', player_list[:3])
except Exception:
    pass
try:
    print('DEBUG sample player_details[:2]=', player_details[:2])
except Exception:
    pass
try:
    print('DEBUG sample final_player_list[:2]=', final_player_list[:2])
except Exception:
    pass
try:
    print('DEBUG sample player_list_lequipe[:3]=', player_list_lequipe[:3])
except Exception:
    pass

if not final_player:
    # If merged list is empty, try fallback to final_player_list (raw Transfermarkt data)
    if final_player_list:
        print("Warning: merged list 'final_player' is empty — falling back to 'final_player_list'")
        final_player = [(
            p[0],  # player_id
            p[1],  # name
            p[2],  # club
            p[3],  # club_value
            p[4],  # birth
            None,  # weight unknown
            p[5],  # height
            p[6],  # country
            p[7],  # role
            p[8],  # foot
            p[9],  # transfers
            p[10]  # injuries
        ) for p in final_player_list]
    else:
        # Both lists are empty — produce an empty DataFrame with the expected columns
        print("Error: Both 'final_player' and 'final_player_list' are empty. No player data available.")
        # Print diagnostics to help debugging
        try:
            print(f"len(player_list)={len(player_list)}")
        except NameError:
            print("player_list not defined")
        try:
            print(f"len(clubs_list)={len(clubs_list)}")
        except NameError:
            print("clubs_list not defined")
        try:
            print(f"len(player_list_lequipe)={len(player_list_lequipe)}")
        except NameError:
            print("player_list_lequipe not defined")
        try:
            print(f"len(player_details)={len(player_details)}")
        except NameError:
            print("player_details not defined")
        try:
            print(f"len(clubs_list_lequipe)={len(clubs_list_lequipe)}")
        except NameError:
            print("clubs_list_lequipe not defined")

        df_player = pd.DataFrame(columns=["id", "name", "club", "club_value", "birth", "weight", "height", "country", "role", "foot", "transfers", "injuries"])
        print("Created empty DataFrame with expected columns. Exiting gracefully.")
        # Show empty DataFrame summary and stop further processing
        print(df_player.info())
        # Optionally, you could exit here. For now we continue so downstream code (if any) can run.
else:
    df_player = pd.DataFrame(final_player)
    df_player.columns = ["id", "name", "club", "club_value", "birth", "weight", "height", "country", "role", "foot", "transfers", "injuries"]

# Display basic information about the dataset
print("\n" + "="*80)
print("DATASET SUMMARY")
print("="*80)
print(f"\nDataset shape: {df_player.shape[0]} players x {df_player.shape[1]} features")
print(f"\nFirst few rows of the dataset:")
print(df_player.head())
print(f"\nDataset info:")
print(df_player.info())
print(f"\nColumn names and types:")
print(df_player.dtypes)

# --- Export result to CSV --------------------------------------------------
csv_filename = "players_dataset.csv"
# Use utf-8-sig so Excel on Windows reads accents correctly
try:
    df_player.to_csv(csv_filename, index=False, encoding='utf-8-sig')
    print(f"Saved dataset to: {csv_filename}")
except Exception as e:
    print(f"Warning: failed to save CSV: {e}")
                                       