# ===================== Import the libraries required for data analysis ====================
import pandas as pd # Core Data Processing Library (data loading, cleaning, and analysis)
import matplotlib.pyplot as plt # Base library for creating static visualizations
import seaborn as sns # Base library for creating static visualizations
import numpy as np # Library for numerical calculations and handling missing values
import matplotlib.ticker as ticker # Tool to customize axis tick intervals
from matplotlib.patches import Patch # Tool to create custom colored legend elements

# ========================= Define the file path ===================================
import os
DATA_PATH = os.path.join(os.path.dirname(__file__), "WorldEnergy.csv")

# ===================== Set global plotting style for all figures ==========================
plt.style.use('seaborn-v0_8-whitegrid') # Use clean white grid background style
sns.set_context("talk", font_scale=0.8) # Set font size and scale for presentation quality

# ======================== Main function: Generate 8 figures =========================
def run_comprehensive_audit_final_v9():
    print(f" Start (Total 8 Figures)...")
    
    # ==================== Before Figure: Load and clean the dataset ======================
    try:
        df = pd.read_csv(DATA_PATH, encoding='utf-8-sig')  # Read CSV file with UTF-8 encoding to support special characters
    except Exception as e:
        print(f"Read failed: {e}")  # Print error message if file reading fails
        return

    df.columns = df.columns.str.strip() # Remove extra spaces from column names to prevent key errors
    countries = ['China', 'Japan', 'South Korea', 'Indonesia', 'Thailand', 'Vietnam', 'Malaysia', 'Laos']  # Define the list of 8 Asian countries selected for analysis
    df_8 = df[(df['country'].isin(countries)) & (df['year'] >= 2000)].copy() # Filter data: keep only selected countries and records from year 2000 onwards
    df_8['gdp_trillion'] = df_8['gdp'] / 1e12  # Convert GDP from USD to Trillion USD for better readability in plots

    # ============= Figure 1 & 2: GDP Growth of 8 Asian Economies (2000-2022) ==============    
        # Figure 1: GDP Growth Trend for China (Single Country Line Plot)
    plt.figure(figsize=(10, 6))
    sns.lineplot(data=df_8[df_8['country'] == 'China'], x='year', y='gdp_trillion', color='#e74c3c', linewidth=3.5)    # Plot China's GDP trend with red color and thick line
    plt.title('Figure 1: GDP Growth of China (2000-2022)', pad=20, weight='bold')
    plt.ylabel('GDP (Trillion USD)'); plt.xlabel('Year')
    plt.gca().xaxis.set_major_locator(ticker.MultipleLocator(3)) # Set X-axis ticks to show every 3 years
    plt.tight_layout(); plt.savefig('Fig1_GDP_China.png', dpi=300); plt.show() # Save high-resolution image
        # Figure 2: GDP Growth Trends for the other 7 Asian Economies
    plt.figure(figsize=(12, 7))
    others_7 = [c for c in countries if c != 'China']   # Exclude China from the country list
    sns.lineplot(data=df_8[df_8['country'].isin(others_7)], x='year', y='gdp_trillion', hue='country', palette='tab10', linewidth=2.5)  
    plt.title('Figure 2: GDP Growth of 7 Asian Economies (2000-2022)', pad=20, weight='bold')
    plt.ylabel('GDP (Trillion USD)'); plt.xlabel('Year')
    plt.legend(bbox_to_anchor=(1.02, 1), loc='upper left'); plt.tight_layout()  # Place legend outside the plot for clarity
    plt.savefig('Fig2_GDP_Others.png', dpi=300); plt.show()

    # ======================== Figure 3:  Decoupling Heatmap =========================
        # Define time periods for decoupling calculation
    periods = [(2000, 2004), (2004, 2007), (2007, 2010), (2010, 2013), (2013, 2016), (2016, 2019), (2019, 2022)]
    audit_res = []
        # Loop through each country and time period to calculate decoupling indicators
    for c in countries:
        c_df = df[df['country'] == c]
        for s, e in periods:
            sr, er = c_df[c_df['year'] == s], c_df[c_df['year'] == e]
            if sr.empty or er.empty: g, em, en = np.nan, np.nan, np.nan
            else:
                # Calculate GDP growth rate
                g = (er['gdp'].values[0] - sr['gdp'].values[0]) / sr['gdp'].values[0]
                # Calculate emission elasticity (emission growth rate / GDP growth rate)
                em = ((er['greenhouse_gas_emissions'].values[0] - sr['greenhouse_gas_emissions'].values[0]) / sr['greenhouse_gas_emissions'].values[0]) / g if g != 0 else np.nan
                # Calculate energy elasticity (energy consumption growth rate / GDP growth rate)
                en = ((er['primary_energy_consumption'].values[0] - sr['primary_energy_consumption'].values[0]) / sr['primary_energy_consumption'].values[0]) / g if g != 0 else np.nan
            audit_res.append({'Country': c, 'Period': f"{s}-{e}", 'g_gdp': g, 'e_emis': em, 'e_ener': en})
    
    df_a = pd.DataFrame(audit_res) # Convert results list to DataFrame for analysis
    def cls_logic(row, col): # Function to classify decoupling status into levels based on elasticity values
        e, g = row[col], row['g_gdp']
        if pd.isna(g) or pd.isna(e): return np.nan
        if g <= 0: return -1
        if e >= 1: return 4
        elif 0.7 <= e < 1: return 3
        elif 0.3 <= e < 0.7: return 2
        elif 0 < e < 0.3: return 1
        else: return 0
        # Assign decoupling levels to each country and time period and generate heatmap data
    df_a['s_emis'], df_a['s_ener'] = df_a.apply(lambda r: cls_logic(r, 'e_emis'), axis=1), df_a.apply(lambda r: cls_logic(r, 'e_ener'), axis=1)
    p1, p2 = df_a.pivot(index='Country', columns='Period', values='s_emis').reindex(countries), df_a.pivot(index='Country', columns='Period', values='s_ener').reindex(countries)
    p1.index, p2.index = [f"{c} | e_Emis" for c in p1.index], [f"{c} | e_Ener" for c in p2.index]
        # Plot heatmap data
    plt.figure(figsize=(18, 11))
    cmap = sns.color_palette(["#bdc3c7", "#9bf6ff", "#caffbf", "#fdffb6", "#ffd6a5", "#ffadad"])
    sns.heatmap(pd.concat([p1, p2]).sort_index(), cmap=cmap, linewidths=1.5, linecolor='white', cbar=False, vmin=-1, vmax=4)
    plt.title('Figure 3: Decoupling Heatmap (2000-2022)', weight='bold', size=18, pad=30)
    
    legend_els = [Patch(facecolor='#bdc3c7', label='Economic recession or stagnation (G_gdp ≤ 0)'),
                  Patch(facecolor='#ffadad', label='Un-decoupled (e ≥ 1)'),
                  Patch(facecolor='#ffd6a5', label='Weak Relative Decoupling (0.7 ≤ e < 1)'),
                  Patch(facecolor='#fdffb6', label='Moderate Relative Decoupling (0.3 ≤ e < 0.7)'),
                  Patch(facecolor='#caffbf', label='Strong Relative Decoupling (0 < e < 0.3)'),
                  Patch(facecolor='#9bf6ff', label='Complete Decoupling (e ≤ 0)')]
    plt.legend(handles=legend_els, bbox_to_anchor=(1.02, 1), loc='upper left', title="Decoupling Status")
    plt.tight_layout(); plt.savefig('Fig3_Heatmap.png', dpi=300); plt.show()

    # ============== Figure 4: Annual Evolution of Energy Intensity (2000-2022) ===============
    plt.figure(figsize=(18, 8))
    sns.heatmap(df_8.pivot_table(index='country', columns='year', values='energy_per_gdp').reindex(countries), cmap='YlGnBu_r', linewidths=0.5) # Data
    plt.title('Figure 4: Annual Evolution of Energy Intensity (2000-2022)', weight='bold'); plt.xticks(rotation=45)
    plt.tight_layout(); plt.savefig('Fig4_Intensity.png', dpi=300); plt.show()

    # =================== Figure 5 & 6: Energy Mix of 7 Countries (No Laos) ================
    def plot_energy_mix(group, fig_no, tag):
        fig, axes = plt.subplots(2, 2, figsize=(20, 12), sharex=True) # 2x2 subgraph
        axes_list = axes.flatten()
        srcs = {'Coal': 'coal_share_energy', 'Oil': 'oil_share_energy', 'Gas': 'gas_share_energy', 'Nuclear': 'nuclear_share_energy', 'Renewables': 'renewables_share_energy'} # Data
        clrs = ['#34495e', '#7f8c8d', '#3498db', '#9b59b6', '#2ecc71']
        
        for i, country in enumerate(group):
            ax = axes_list[i]
            c_d = df_8[df_8['country'] == country].sort_values('year')
            ax.stackplot(c_d['year'], [c_d[col].fillna(0) for col in srcs.values()], labels=srcs.keys(), colors=clrs, alpha=0.8)
            ax.set_title(country, weight='bold'); ax.set_ylim(0, 100); ax.set_ylabel('Share (%)')
            ax.xaxis.set_major_locator(ticker.MultipleLocator(5))
        
        if len(group) < 4:
            for j in range(len(group), 4): fig.delaxes(axes_list[j])
            
        handles, labels = axes_list[0].get_legend_handles_labels()
        fig.legend(handles, labels, loc='lower center', ncol=5, bbox_to_anchor=(0.5, 0.02), title="Energy Sources")
        plt.suptitle(f'Figure {fig_no}: Energy Mix Evolution - {tag}', weight='bold', size=20, y=1.02)
        plt.tight_layout(rect=[0, 0.05, 1, 0.98]); plt.savefig(f'Fig{fig_no}_Mix_{tag}.png', dpi=300); plt.show()

    plot_energy_mix(['Japan', 'South Korea', 'China', 'Malaysia'], 5, "Group_A")
    plot_energy_mix(['Thailand', 'Indonesia', 'Vietnam'], 6, "Group_B")

    # ===================Figure 7: Laos Electricity Production Mix =======================
    plt.figure(figsize=(12, 7))
    lao = df_8[df_8['country'] == 'Laos'].sort_values('year')
    e_s = {'Renewables': 'renewables_share_elec', 'Coal': 'coal_share_elec', 'Gas': 'gas_share_elec', 'Oil': 'oil_share_elec', 'Nuclear': 'nuclear_share_elec'} # Data
    plt.stackplot(lao['year'], [lao[c].fillna(0) for c in e_s.values()], labels=e_s.keys(), colors=['#2ecc71', '#555555', '#3498db', '#bdc3c7', '#9b59b6'], alpha=0.9)
    plt.title('Figure 7: Laos Electricity Production Mix', weight='bold'); plt.legend(loc='upper left', bbox_to_anchor=(1, 1))
    plt.tight_layout(); plt.savefig('Fig7_Laos_Elec.png', dpi=300); plt.show()

    # ==============Figure 8: Net Electricity Imports (P1 vs P2 Average) =====================
    imp_col = 'net_elec_imports' if 'net_elec_imports' in df.columns else 'net_electricity_imports'
    p1 = df_8[(df_8['year'] >= 2001) & (df_8['year'] <= 2011)].groupby('country')[imp_col].mean()   # P1 = Average net electricity imports, 2001–2011
    p2 = df_8[(df_8['year'] >= 2012) & (df_8['year'] <= 2022)].groupby('country')[imp_col].mean()   # P2 = Average net electricity imports, 2012–2022
    db = pd.DataFrame({'P1': p1, 'P2': p2}).reindex(countries).sort_values('P2')
    
    plt.figure(figsize=(12, 9))
    for i, (c, row) in enumerate(db.iterrows()):
        plt.plot([row['P1'], row['P2']], [i, i], color='#95a5a6', linewidth=3, zorder=1)
        plt.scatter(row['P1'], i, color='#3498db', s=180, label='P1 Avg (2001-2011)' if i == 0 else "", zorder=2)
        plt.scatter(row['P2'], i, color='#e74c3c', s=180, label='P2 Avg (2012-2022)' if i == 0 else "", zorder=2)
        plt.text(row['P1'], i+0.2, f"{row['P1']:.1f}", ha='center', fontsize=10)
        plt.text(row['P2'], i+0.2, f"{row['P2']:.1f}", ha='center', fontsize=10, weight='bold')
    plt.yticks(range(len(db)), db.index); plt.axvline(0, color='black', linestyle='--'); plt.legend(loc='lower right')
    plt.title('Figure 8: Net Electricity Imports (P1 vs P2 Average)', weight='bold')
    plt.xlabel('Net Electricity Imports (TWh)')
    plt.tight_layout(); plt.savefig('Fig8_Dumbbell.png', dpi=300); plt.show()
# ========================= Finally: Run the main function ===========================
if __name__ == "__main__":
    run_comprehensive_audit_final_v9()
