import re
import pandas as pd
import numpy as np
import xgboost as xgb
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error
import matplotlib.pyplot as plt
import seaborn as sns

sns.set_style("whitegrid")

df = pd.read_csv("epl_final.csv")




required = ["Season","HomeTeam","AwayTeam","FullTimeHomeGoals","FullTimeAwayGoals","FullTimeResult"]
for c in required:
    if c not in df.columns:
        raise KeyError(f"Required column missing in epl_final.csv: {c}")


for c in ["HomeTeam","AwayTeam"]:
    df[c] = df[c].astype(str).str.strip()


name_map = {
    "Manchester United": "Man United",
    "Manchester City": "Man City",
    "Newcastle United": "Newcastle",
    "Nottingham Forest": "Nott'm Forest",
    "Tottenham Hotspur": "Tottenham",
    "Wolverhampton Wanderers": "Wolves",
    "West Ham United": "West Ham",
    "Leeds United": "Leeds",
    "Burnley FC": "Burnley",
    "Sunderland AFC": "Sunderland"
}
df["HomeTeam"] = df["HomeTeam"].replace(name_map)
df["AwayTeam"] = df["AwayTeam"].replace(name_map)


df["HomePts"] = df["FullTimeResult"].map({"H":3, "D":1, "A":0})
df["AwayPts"] = df["FullTimeResult"].map({"A":3, "D":1, "H":0})


home = df.groupby(["Season","HomeTeam"]).agg(
    W_home=("FullTimeResult", lambda x: (x=="H").sum()),
    D_home=("FullTimeResult", lambda x: (x=="D").sum()),
    L_home=("FullTimeResult", lambda x: (x=="A").sum()),
    GF_home=("FullTimeHomeGoals","sum"),
    GA_home=("FullTimeAwayGoals","sum"),
    Pts_home=("HomePts","sum"),
    Shots_home=("HomeShots","sum") if "HomeShots" in df.columns else ("HomeTeam", lambda x: 0),
    SOT_home=("HomeShotsOnTarget","sum") if "HomeShotsOnTarget" in df.columns else ("HomeTeam", lambda x: 0),
    Yel_home=("HomeYellowCards","sum") if "HomeYellowCards" in df.columns else ("HomeTeam", lambda x: 0),
    Red_home=("HomeRedCards","sum") if "HomeRedCards" in df.columns else ("HomeTeam", lambda x: 0)
).reset_index().rename(columns={"HomeTeam":"Club"})


away = df.groupby(["Season","AwayTeam"]).agg(
    W_away=("FullTimeResult", lambda x: (x=="A").sum()),
    D_away=("FullTimeResult", lambda x: (x=="D").sum()),
    L_away=("FullTimeResult", lambda x: (x=="H").sum()),
    GF_away=("FullTimeAwayGoals","sum"),
    GA_away=("FullTimeHomeGoals","sum"),
    Pts_away=("AwayPts","sum"),
    Shots_away=("AwayShots","sum") if "AwayShots" in df.columns else ("AwayTeam", lambda x: 0),
    SOT_away=("AwayShotsOnTarget","sum") if "AwayShotsOnTarget" in df.columns else ("AwayTeam", lambda x: 0),
    Yel_away=("AwayYellowCards","sum") if "AwayYellowCards" in df.columns else ("AwayTeam", lambda x: 0),
    Red_away=("AwayRedCards","sum") if "AwayRedCards" in df.columns else ("AwayTeam", lambda x: 0)
).reset_index().rename(columns={"AwayTeam":"Club"})


season_stats = pd.merge(home, away, on=["Season","Club"], how="outer").fillna(0)


season_stats["W"] = season_stats["W_home"] + season_stats["W_away"]
season_stats["D"] = season_stats["D_home"] + season_stats["D_away"]
season_stats["L"] = season_stats["L_home"] + season_stats["L_away"]
season_stats["GF"] = season_stats["GF_home"] + season_stats["GF_away"]
season_stats["GA"] = season_stats["GA_home"] + season_stats["GA_away"]
season_stats["Pts"] = season_stats["Pts_home"] + season_stats["Pts_away"]
season_stats["GD"] = season_stats["GF"] - season_stats["GA"]


season_stats["Shots"] = season_stats.get("Shots_home",0) + season_stats.get("Shots_away",0)
season_stats["SOT"] = season_stats.get("SOT_home",0) + season_stats.get("SOT_away",0)
season_stats["Yel"] = season_stats.get("Yel_home",0) + season_stats.get("Yel_away",0)
season_stats["Red"] = season_stats.get("Red_home",0) + season_stats.get("Red_away",0)


season_stats = season_stats[["Season","Club","W","D","L","GF","GA","GD","Pts","Shots","SOT","Yel","Red"]].copy()
num_cols = ["W","D","L","GF","GA","GD","Pts","Shots","SOT","Yel","Red"]
season_stats[num_cols] = season_stats[num_cols].astype(float)


season_stats["season_start"] = season_stats["Season"].astype(str).str.extract(r'(\d{4})')[0]
season_stats["season_start"] = pd.to_numeric(season_stats["season_start"], errors="coerce")

analysis_period = season_stats[
    (season_stats["season_start"] >= 2010) & (season_stats["season_start"] <= 2024)
].copy()

if analysis_period.empty:
    raise ValueError("No seasons found in range 2010-2024. Check Season format in CSV.")


avg_cols = ["W","D","L","GF","GA","GD","Pts","Shots","SOT","Yel","Red"]
latest_data = (
    analysis_period.groupby("Club")[avg_cols]
    .mean()
    .reset_index()
)


latest_data["Club"] = latest_data["Club"].astype(str).str.strip()

current_teams = [
    "Arsenal","Man City","Chelsea","Liverpool","Tottenham","Man United",
    "Newcastle","Nott'm Forest","Brighton","Aston Villa","Crystal Palace",
    "Brentford","West Ham","Bournemouth","Everton","Wolves","Fulham",
    "Burnley","Leeds","Sunderland"
]


def norm(s):
    return re.sub(r'[^a-z0-9]','', str(s).lower())


latest_norm_map = { norm(c): c for c in latest_data["Club"].unique() }


missing = []
rows_to_add = []
for team in current_teams:
    n = norm(team)
    if n in latest_norm_map:
       
        orig = latest_norm_map[n]
        
        if orig != team:
            row = latest_data[latest_data["Club"]==orig].copy()
            row["Club"] = team
            rows_to_add.append(row)
           
    else:
        
        found = None
        for cand in latest_data["Club"].unique():
            if n in norm(cand) or norm(cand) in n:
                found = cand
                break
        if found:
            row = latest_data[latest_data["Club"]==found].copy()
            row["Club"] = team
            rows_to_add.append(row)
        else:
            missing.append(team)


if rows_to_add:
    latest_data = pd.concat([latest_data] + rows_to_add, ignore_index=True)


if missing:
    league_bottom_mean = latest_data.sort_values("Pts").head(5)[avg_cols].mean()
    for t in missing:
        tmp = league_bottom_mean.to_dict()
        tmp["Club"] = t
        rows_to_add.append(pd.DataFrame([tmp]))
    if rows_to_add:
        latest_data = pd.concat([latest_data] + rows_to_add, ignore_index=True)


latest_data = latest_data.drop_duplicates(subset="Club", keep="first")
latest_data = latest_data[latest_data["Club"].isin(current_teams)].reset_index(drop=True)



train_df = analysis_period.copy()
X = train_df[["W","D","L","GF","GA","GD","Shots","SOT","Yel","Red"]]
y = train_df["Pts"]


X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

xgb_model = xgb.XGBRegressor(objective="reg:squarederror",
                             n_estimators=400, learning_rate=0.05, max_depth=6,
                             subsample=0.8, colsample_bytree=0.8, random_state=42)
xgb_model.fit(X_train, y_train)

y_pred = xgb_model.predict(X_test)
rmse = mean_squared_error(y_test, y_pred, squared=False)
print(f"XGBoost trained on seasons 2010–2024. Validation RMSE = {rmse:.2f}")


feature_cols = ["W","D","L","GF","GA","GD","Shots","SOT","Yel","Red"]
latest_data["XGB_Pts"] = xgb_model.predict(latest_data[feature_cols])


latest_data = latest_data.sort_values("XGB_Pts", ascending=False).reset_index(drop=True)
latest_data["XGB_PredPos"] = latest_data.index + 1


user_pred = pd.read_excel("predicted_25_26.xlsx")


if "Rank" in user_pred.columns:
    user_pred = user_pred.rename(columns={"Rank":"PredictedPos"})
if "Club" in user_pred.columns:
    user_pred = user_pred.rename(columns={"Club":"Team"})

if "Predicted_Pts_25_26" not in user_pred.columns and "PredictedPts" in user_pred.columns:
    user_pred = user_pred.rename(columns={"PredictedPts":"Predicted_Pts_25_26"})


user_pred["Team"] = user_pred["Team"].astype(str).str.strip()


club_norm_to_club = { norm(c): c for c in latest_data["Club"].unique() }

def map_to_club(team_name):
    n = norm(team_name)
    if n in club_norm_to_club:
        return club_norm_to_club[n]
   
    for k,v in club_norm_to_club.items():
        if n in k or k in n:
            return v
    return team_name  

user_pred["Club_for_merge"] = user_pred["Team"].apply(map_to_club)

merge_left = user_pred[["Team","PredictedPos","Predicted_Pts_25_26","Club_for_merge"]].copy()
merge_left = merge_left.rename(columns={"Club_for_merge":"Club"})


compare = pd.merge(merge_left, latest_data[["Club","XGB_Pts","XGB_PredPos"]], on="Club", how="left")

if compare["XGB_Pts"].isna().any():
    fill_pts = latest_data["XGB_Pts"].nsmallest(5).mean()
    compare["XGB_Pts"].fillna(fill_pts, inplace=True)
   
    tmp = compare.sort_values("XGB_Pts", ascending=False).reset_index(drop=True)
    tmp["XGB_PredPos"] = tmp.index + 1
   
    compare = compare.drop(columns=["XGB_PredPos"], errors="ignore")
    compare = compare.merge(tmp[["Club","XGB_PredPos"]], on="Club", how="left")


compare["PredictedPos"] = compare["PredictedPos"].astype(int)
compare["XGB_PredPos"] = compare["XGB_PredPos"].astype(int)
compare["Difference"] = (compare["PredictedPos"] - compare["XGB_PredPos"]).abs()
compare["Risk Flag"] = compare["Difference"].apply(lambda x: " At risk" if x >= 3 else " Stable")


final_out = compare[["Team","PredictedPos","Predicted_Pts_25_26","XGB_Pts","XGB_PredPos","Difference","Risk Flag"]].copy()
final_out = final_out.sort_values("PredictedPos").reset_index(drop=True)


final_out.to_excel("xgboost_comparison_25_26.xlsx", index=False)
print(" Saved comparison to xgboost_comparison_25_26.xlsx")



heat_df = final_out.set_index("Team")[["PredictedPos","XGB_PredPos","Difference"]].astype(float)
plt.figure(figsize=(10,12))
sns.heatmap(heat_df, annot=True, fmt=".0f", cmap="coolwarm", cbar=False, linewidths=0.5)
plt.title("Your Predicted Pos vs XGBoost Pos (abs diff shown)")
plt.show()

bar_df = final_out.copy().sort_values("XGB_Pts", ascending=False)
plt.figure(figsize=(10,8))
y_pos = np.arange(len(bar_df))
width = 0.4
plt.barh(y_pos - width/2, bar_df["Predicted_Pts_25_26"].fillna(0), height=width, label="Your Predicted Points")
plt.barh(y_pos + width/2, bar_df["XGB_Pts"], height=width, label="XGBoost Predicted Points", alpha=0.9)
plt.yticks(y_pos, bar_df["Team"])
plt.gca().invert_yaxis()
plt.xlabel("Points")
plt.title("Points: Your Prediction vs XGBoost")
plt.legend()
plt.tight_layout()

plt.show()
