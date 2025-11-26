import streamlit as st
import pandas as pd
import numpy as np
import joblib

# --- 1. Load Model and Essential Training Data ---
try:
    model = joblib.load('smartphone_price_predictor.joblib')

    TRAINING_MEANS = {
        'display_frequency': 111.46,
    }

    OHE_COLUMNS = [
        'brand_Samsung', 'brand_Xiaomi', 'brand_Apple', 'brand_Huawei', 
        'os_Android', 'os_iOS', 'os_Harmony', 'charging_type_Fast', 'brand_asus', 'brand_gionee', 'brand_google', 'brand_honor', 'brand_huawei', 'brand_infinix', 'brand_iqoo', 'brand_itel', 'brand_jio', 'brand_lava', 'brand_letv', 'brand_lg', 'brand_lyf', 'brand_micromax', 'brand_motorola', 'brand_nokia', 'brand_nothing', 'brand_nubia', 'brand_oneplus', 'brand_oppo', 'brand_others', 'brand_oukitel', 'brand_poco', 'brand_realme', 'brand_redmi', 'brand_samsung', 'brand_sony', 'brand_tecno', 'brand_vivo', 'brand_xiaomi', 'os_Android', 'os_Android v10', 'os_Android v10.0', 'os_Android v11', 'os_Android v11.0', 'os_Android v12', 'os_Android v12.1', 'os_Android v13', 'os_Android v14', 'os_Android v4.4.2 (KitKat)', 'os_Android v5.1 (Lollipop)', 'os_Android v5.1.1 (Lollipop)', 'os_Android v6.0 (Marshmallow)', 'os_Android v7.1 (Nougat)', 'os_Android v8.0 (Oreo)', 'os_Android v8.1 (Oreo)', 'os_Android v9 (Pie)', 'os_Android v9.0 (Pie)', 'os_Bluetooth', 'os_EMUI v12', 'os_Harmony v2.0', 'os_HarmonyOS v2', 'os_HarmonyOS v2.0', 'os_Hongmeng OS v3.0', 'os_Hongmeng OS v4.0', 'os_Memory Card (Hybrid)', 'os_Memory Card (Hybrid), upto 256\u2009GB', 'os_Memory Card (Hybrid), upto 2\u2009TB', 'os_Memory Card Not Supported', 'os_Memory Card Supported, upto 128\u2009GB', 'os_No FM Radio', 'os_Pragati OS (Powered by Android)', 'os_iOS v13', 'os_iOS v13.0', 'os_iOS v14.0', 'os_iOS v15', 'os_iOS v15.0', 'os_iOS v16', 'os_undefined', 'charging_type_Slow', 'Processor_Name_A13 Bionic', 'Processor_Name_Bionic A14', 'Processor_Name_Bionic A15', 'Processor_Name_Dimensity  1200 Max', 'Processor_Name_Dimensity  1300', 'Processor_Name_Dimensity  700 5G', 'Processor_Name_Dimensity  810 5G', 'Processor_Name_Dimensity  8100', 'Processor_Name_Dimensity  8200', 'Processor_Name_Dimensity  900', 'Processor_Name_Dimensity  900 5G', 'Processor_Name_Dimensity  9000', 'Processor_Name_Dimensity  920 5G', 'Processor_Name_Dimensity  930', 'Processor_Name_Dimensity 1000+', 'Processor_Name_Dimensity 1080', 'Processor_Name_Dimensity 1100 5G', 'Processor_Name_Dimensity 1200', 'Processor_Name_Dimensity 1300', 'Processor_Name_Dimensity 700', 'Processor_Name_Dimensity 700 5G', 'Processor_Name_Dimensity 720', 'Processor_Name_Dimensity 800U', 'Processor_Name_Dimensity 810', 'Processor_Name_Dimensity 810 5G', 'Processor_Name_Dimensity 8100', 'Processor_Name_Dimensity 8100 Max', 'Processor_Name_Dimensity 8100 Ultra', 'Processor_Name_Dimensity 8100-Max', 'Processor_Name_Dimensity 8200', 'Processor_Name_Dimensity 900', 'Processor_Name_Dimensity 9000', 'Processor_Name_Dimensity 9000 Plus', 'Processor_Name_Dimensity 920 5G', 'Processor_Name_Dimensity 9200', 'Processor_Name_Dimensity 930', 'Processor_Name_Exynos  1280', 'Processor_Name_Exynos  2100', 'Processor_Name_Exynos  850', 'Processor_Name_Exynos  9611', 'Processor_Name_Exynos  990', 'Processor_Name_Exynos 1200', 'Processor_Name_Exynos 1280', 'Processor_Name_Exynos 1330', 'Processor_Name_Exynos 2100', 'Processor_Name_Exynos 7885', 'Processor_Name_Exynos 7904', 'Processor_Name_Exynos 850', 'Processor_Name_Exynos 9611', 'Processor_Name_Exynos 9810', 'Processor_Name_Exynos 9820', 'Processor_Name_Exynos 9825', 'Processor_Name_Exynos 990', 'Processor_Name_Fusion APL1024', 'Processor_Name_Google  Tensor', 'Processor_Name_Google  Tensor G2', 'Processor_Name_Google Tensor', 'Processor_Name_Google Tensor G2', 'Processor_Name_Helio   G90T', 'Processor_Name_Helio  G25', 'Processor_Name_Helio  G37', 'Processor_Name_Helio  G85', 'Processor_Name_Helio  G88', 'Processor_Name_Helio  G90T', 'Processor_Name_Helio  G95', 'Processor_Name_Helio  G96', 'Processor_Name_Helio  G99', 'Processor_Name_Helio  P22', 'Processor_Name_Helio  P35', 'Processor_Name_Helio  P65', 'Processor_Name_Helio A22', 'Processor_Name_Helio A25', 'Processor_Name_Helio G25', 'Processor_Name_Helio G35', 'Processor_Name_Helio G37', 'Processor_Name_Helio G70', 'Processor_Name_Helio G80', 'Processor_Name_Helio G85', 'Processor_Name_Helio G88', 'Processor_Name_Helio G95', 'Processor_Name_Helio G96', 'Processor_Name_Helio G99', 'Processor_Name_Helio MT6580', 'Processor_Name_Helio P22', 'Processor_Name_Helio P23', 'Processor_Name_Helio P35', 'Processor_Name_Helio P60', 'Processor_Name_Helio P70', 'Processor_Name_Helio P95', 'Processor_Name_Kirin  810', 'Processor_Name_Kirin  9000', 'Processor_Name_Kirin  990', 'Processor_Name_Kirin 659', 'Processor_Name_Kirin 9000E', 'Processor_Name_Kirin 990', 'Processor_Name_Qualcomm 215', 'Processor_Name_Qualcomm Snapdragon 625', 'Processor_Name_Qualcomm Snapdragon 670', 'Processor_Name_SC9863A', 'Processor_Name_Samsung Exynos 7885', 'Processor_Name_Sanpdragon 680', 'Processor_Name_Snapdragon  210', 'Processor_Name_Snapdragon  4 Gen 1', 'Processor_Name_Snapdragon  439', 'Processor_Name_Snapdragon  480', 'Processor_Name_Snapdragon  480+', 'Processor_Name_Snapdragon  6 Gen 1', 'Processor_Name_Snapdragon  662', 'Processor_Name_Snapdragon  665', 'Processor_Name_Snapdragon  675', 'Processor_Name_Snapdragon  680', 'Processor_Name_Snapdragon  690', 'Processor_Name_Snapdragon  695', 'Processor_Name_Snapdragon  7 Gen1', 'Processor_Name_Snapdragon  712', 'Processor_Name_Snapdragon  720G', 'Processor_Name_Snapdragon  730G', 'Processor_Name_Snapdragon  732G', 'Processor_Name_Snapdragon  750G', 'Processor_Name_Snapdragon  765G', 'Processor_Name_Snapdragon  778G', 'Processor_Name_Snapdragon  778G Plus', 'Processor_Name_Snapdragon  782G', 'Processor_Name_Snapdragon  8 Gen1', 'Processor_Name_Snapdragon  8 Gen2', 'Processor_Name_Snapdragon  8+ Gen1', 'Processor_Name_Snapdragon  810', 'Processor_Name_Snapdragon  855', 'Processor_Name_Snapdragon  865', 'Processor_Name_Snapdragon  870', 'Processor_Name_Snapdragon  888', 'Processor_Name_Snapdragon  888+', 'Processor_Name_Snapdragon 205', 'Processor_Name_Snapdragon 4 Gen 1', 'Processor_Name_Snapdragon 425', 'Processor_Name_Snapdragon 439', 'Processor_Name_Snapdragon 450', 'Processor_Name_Snapdragon 460', 'Processor_Name_Snapdragon 480+', 'Processor_Name_Snapdragon 6 Gen 1', 'Processor_Name_Snapdragon 615', 'Processor_Name_Snapdragon 662', 'Processor_Name_Snapdragon 665', 'Processor_Name_Snapdragon 675', 'Processor_Name_Snapdragon 678', 'Processor_Name_Snapdragon 680', 'Processor_Name_Snapdragon 690', 'Processor_Name_Snapdragon 695', 'Processor_Name_Snapdragon 7 Gen1', 'Processor_Name_Snapdragon 710', 'Processor_Name_Snapdragon 712', 'Processor_Name_Snapdragon 720G', 'Processor_Name_Snapdragon 730', 'Processor_Name_Snapdragon 730G', 'Processor_Name_Snapdragon 732G', 'Processor_Name_Snapdragon 765G', 'Processor_Name_Snapdragon 778G', 'Processor_Name_Snapdragon 778G Plus', 'Processor_Name_Snapdragon 778G+', 'Processor_Name_Snapdragon 8 Gen1', 'Processor_Name_Snapdragon 8 Gen2', 'Processor_Name_Snapdragon 8+ Gen1', 'Processor_Name_Snapdragon 801', 'Processor_Name_Snapdragon 835', 'Processor_Name_Snapdragon 845', 'Processor_Name_Snapdragon 855', 'Processor_Name_Snapdragon 855+', 'Processor_Name_Snapdragon 860', 'Processor_Name_Snapdragon 865', 'Processor_Name_Snapdragon 870', 'Processor_Name_Snapdragon 888', 'Processor_Name_Snapdragon 888+', 'Processor_Name_Snapdragon MSM8909', 'Processor_Name_Snapdragon MSM8939', 'Processor_Name_Snapdragon QM215', 'Processor_Name_Spreadtrum  SC7731', 'Processor_Name_Spreadtrum  SC7731E', 'Processor_Name_Spreadtrum  SC9832E', 'Processor_Name_Tiger  T310', 'Processor_Name_Tiger  T610', 'Processor_Name_Tiger  T616', 'Processor_Name_Tiger T310', 'Processor_Name_Tiger T606', 'Processor_Name_Tiger T610', 'Processor_Name_Tiger T612', 'Processor_Name_Tiger T616', 'Processor_Name_Tiger T700', 'Processor_Name_Tiger T7150', 'Processor_Name_Unisoc  A55', 'Processor_Name_Unisoc  SC9832E', 'Processor_Name_Unisoc  SC9836A', 'Processor_Name_Unisoc  SC9863A', 'Processor_Name_Unisoc  SC9863a', 'Processor_Name_Unisoc  T606', 'Processor_Name_Unisoc  T610', 'Processor_Name_Unisoc SC7731E', 'Processor_Name_Unisoc SC9863A', 'Processor_Name_Unisoc T606', 'Processor_Name_Unisoc T610', 'Processor_Name_Unisoc T612', 'Front_camera_[10, 8]', 'Front_camera_[10]', 'Front_camera_[12]', 'Front_camera_[13]', 'Front_camera_[16, 2]', 'Front_camera_[16, 8]', 'Front_camera_[16]', 'Front_camera_[1]', 'Front_camera_[20]', 'Front_camera_[24]', 'Front_camera_[25]', 'Front_camera_[2]', 'Front_camera_[32, 16]', 'Front_camera_[32, 32]', 'Front_camera_[32, 8]', 'Front_camera_[32]', 'Front_camera_[3]', 'Front_camera_[40]', 'Front_camera_[44, 8]', 'Front_camera_[44]', 'Front_camera_[48, 8]', 'Front_camera_[50, 8]', 'Front_camera_[50]', 'Front_camera_[5]', 'Front_camera_[60]', 'Front_camera_[6]', 'Front_camera_[7]', 'Front_camera_[8]', 'Front_camera_[]', 'Rear_camera_[108, 13, 5]', 'Rear_camera_[108, 16, 8]', 'Rear_camera_[108, 2, 2]', 'Rear_camera_[108, 20, 12]', 'Rear_camera_[108, 20, 16]', 'Rear_camera_[108, 2]', 'Rear_camera_[108, 50, 48]', 'Rear_camera_[108, 64, 16]', 'Rear_camera_[108, 8, 2]', 'Rear_camera_[108, 8, 5]', 'Rear_camera_[108, 8, 8]', 'Rear_camera_[108]', 'Rear_camera_[12, 12, 12]', 'Rear_camera_[12, 12, 8]', 'Rear_camera_[12, 12]', 'Rear_camera_[12, 2, 2]', 'Rear_camera_[12, 2]', 'Rear_camera_[12, 5]', 'Rear_camera_[12, 8, 8]', 'Rear_camera_[12]', 'Rear_camera_[13, 2, 2]', 'Rear_camera_[13, 2]', 'Rear_camera_[13, 5, 2]', 'Rear_camera_[13, 8, 2]', 'Rear_camera_[13]', 'Rear_camera_[16, 12, 12]', 'Rear_camera_[16, 13, 13]', 'Rear_camera_[16, 2, 2]', 'Rear_camera_[16, 2]', 'Rear_camera_[16, 5]', 'Rear_camera_[16, 8, 2]', 'Rear_camera_[16]', 'Rear_camera_[2, 9]', 'Rear_camera_[20, 16]', 'Rear_camera_[200, 12, 12]', 'Rear_camera_[200, 13, 2]', 'Rear_camera_[200, 50, 12]', 'Rear_camera_[200, 50, 8]', 'Rear_camera_[200, 8, 2]', 'Rear_camera_[200]', 'Rear_camera_[24, 10, 5]', 'Rear_camera_[24, 8, 5]', 'Rear_camera_[2]', 'Rear_camera_[3, 50, 12]', 'Rear_camera_[3, 50, 50]', 'Rear_camera_[3]', 'Rear_camera_[40]', 'Rear_camera_[48, 12, 5]', 'Rear_camera_[48, 13, 13]', 'Rear_camera_[48, 13, 2]', 'Rear_camera_[48, 13, 8]', 'Rear_camera_[48, 16, 2]', 'Rear_camera_[48, 2, 2]', 'Rear_camera_[48, 2]', 'Rear_camera_[48, 5, 2]', 'Rear_camera_[48, 8, 2]', 'Rear_camera_[48, 8, 5]', 'Rear_camera_[48]', 'Rear_camera_[5, 3]', 'Rear_camera_[50, 12, 10]', 'Rear_camera_[50, 12, 12]', 'Rear_camera_[50, 12, 2]', 'Rear_camera_[50, 12, 5]', 'Rear_camera_[50, 12]', 'Rear_camera_[50, 13, 12]', 'Rear_camera_[50, 13, 2]', 'Rear_camera_[50, 13, 5]', 'Rear_camera_[50, 13, 8]', 'Rear_camera_[50, 13]', 'Rear_camera_[50, 16, 2]', 'Rear_camera_[50, 2, 2]', 'Rear_camera_[50, 2, 3]', 'Rear_camera_[50, 20, 12]', 'Rear_camera_[50, 20, 2]', 'Rear_camera_[50, 2]', 'Rear_camera_[50, 3, 2]', 'Rear_camera_[50, 3]', 'Rear_camera_[50, 48, 12]', 'Rear_camera_[50, 48, 13]', 'Rear_camera_[50, 48, 32]', 'Rear_camera_[50, 48, 48]', 'Rear_camera_[50, 48, 8]', 'Rear_camera_[50, 5, 2]', 'Rear_camera_[50, 50, 10]', 'Rear_camera_[50, 50, 12]', 'Rear_camera_[50, 50, 13]', 'Rear_camera_[50, 50, 16]', 'Rear_camera_[50, 50, 2]', 'Rear_camera_[50, 50, 50]', 'Rear_camera_[50, 50]', 'Rear_camera_[50, 8, 2]', 'Rear_camera_[50, 8]', 'Rear_camera_[50]', 'Rear_camera_[54, 50, 2]', 'Rear_camera_[54, 8, 2]', 'Rear_camera_[5]', 'Rear_camera_[64, 10, 8]', 'Rear_camera_[64, 12, 12]', 'Rear_camera_[64, 12, 2]', 'Rear_camera_[64, 12, 5]', 'Rear_camera_[64, 13, 2]', 'Rear_camera_[64, 13, 5]', 'Rear_camera_[64, 13]', 'Rear_camera_[64, 16, 2]', 'Rear_camera_[64, 16, 8]', 'Rear_camera_[64, 16]', 'Rear_camera_[64, 2, 2]', 'Rear_camera_[64, 20, 2]', 'Rear_camera_[64, 2]', 'Rear_camera_[64, 5, 2]', 'Rear_camera_[64, 50, 13]', 'Rear_camera_[64, 50, 2]', 'Rear_camera_[64, 50, 8]', 'Rear_camera_[64, 50]', 'Rear_camera_[64, 64, 64]', 'Rear_camera_[64, 8, 2]', 'Rear_camera_[64, 8, 5]', 'Rear_camera_[64]', 'Rear_camera_[8, 2, 3]', 'Rear_camera_[8, 3]', 'Rear_camera_[8, 8]', 'Rear_camera_[8]', 'Rear_camera_[]', 'Resolution_[1080, 2160]', 'Resolution_[1080, 2246]', 'Resolution_[1080, 2280]', 'Resolution_[1080, 2316]', 'Resolution_[1080, 2340]', 'Resolution_[1080, 2376]', 'Resolution_[1080, 2388]', 'Resolution_[1080, 2400]', 'Resolution_[1080, 2404]', 'Resolution_[1080, 2408]', 'Resolution_[1080, 2412]', 'Resolution_[1080, 2448]', 'Resolution_[1080, 2460]', 'Resolution_[1080, 2480]', 'Resolution_[1080, 2520]', 'Resolution_[1080, 2640]', 'Resolution_[1116, 2480]', 'Resolution_[1170, 2532]', 'Resolution_[1176, 2400]', 'Resolution_[1200, 2400]', 'Resolution_[1200, 2640]', 'Resolution_[1200, 2652]', 'Resolution_[1212, 2616]', 'Resolution_[1220, 2712]', 'Resolution_[1242, 2688]', 'Resolution_[1260, 2730]', 'Resolution_[1260, 2800]', 'Resolution_[1284, 2778]', 'Resolution_[1288, 2700]', 'Resolution_[1344, 2772]', 'Resolution_[1400, 3200]', 'Resolution_[1440, 1920]', 'Resolution_[1440, 2880]', 'Resolution_[1440, 2960]', 'Resolution_[1440, 3040]', 'Resolution_[1440, 3080]', 'Resolution_[1440, 3088]', 'Resolution_[1440, 3120]', 'Resolution_[1440, 3168]', 'Resolution_[1440, 3200]', 'Resolution_[1440, 3214]', 'Resolution_[1440, 3216]', 'Resolution_[1440, 3412]', 'Resolution_[1520, 720]', 'Resolution_[1560, 720]', 'Resolution_[1600, 720]', 'Resolution_[1612, 720]', 'Resolution_[1640, 720]', 'Resolution_[1644, 3840]', 'Resolution_[1768, 2208]', 'Resolution_[1792, 1920]', 'Resolution_[1812, 2176]', 'Resolution_[1860, 2480]', 'Resolution_[1914, 2160]', 'Resolution_[1916, 2160]', 'Resolution_[2088, 2250]', 'Resolution_[2200, 2480]', 'Resolution_[2220, 1080]', 'Resolution_[240, 320]', 'Resolution_[2400, 1080]', 'Resolution_[2408, 1080]', 'Resolution_[2460, 1080]', 'Resolution_[480, 640]', 'Resolution_[480, 854]', 'Resolution_[640, 960]', 'Resolution_[720, 1280]', 'Resolution_[720, 1440]', 'Resolution_[720, 1480]', 'Resolution_[720, 1520]', 'Resolution_[720, 1544]', 'Resolution_[720, 1560]', 'Resolution_[720, 1600]', 'Resolution_[720, 1612]', 'Resolution_[720, 1640]', 'Resolution_[720, 1650]', 'Resolution_[720, 1680]', 'Resolution_[750, 1334]', 'Resolution_[828, 1792]', 'Resolution_[854, 480]'
    ]
except FileNotFoundError:
    st.error("Model file 'final_smartphone_price_model.joblib' or metadata not found.")
    st.stop()


# --- 2. Preprocessing Class (The Core Pipeline) ---
class PredictPipeline:
    def __init__(self, means, ohe_cols):
        self.means = means
        self.ohe_cols = ohe_cols

    def preprocess(self, input_df):
        # 1. Imputation (Handling the NaNs found in EDA)
        input_df['display_frequency'].fillna(self.means['display_frequency'], inplace=True)
        
        # 2. Feature Engineering (battery_per_gb_ram)
        # Note: We must handle the division by zero error immediately if RAM is 0
        input_df['battery_per_gb_ram'] = np.where(
            input_df['RAM'] == 0, 
            0, # Replace with 0 if RAM is 0 (or a large constant if preferred)
            input_df['battery_watt'] / input_df['RAM']
        )
        
        # 3. One-Hot Encoding (OHE) for all categorical columns
        categorical_cols = ['brand', 'os', 'charging_type'] 
        df_processed = pd.get_dummies(input_df, columns=categorical_cols, drop_first=True)
        
        # 4. Align Columns with Training Data (CRITICAL STEP)
        # Create a blank DataFrame with all OHE columns from training
        df_aligned = pd.DataFrame(0, index=df_processed.index, columns=self.ohe_cols)
        
        # Copy values from the processed DF to the aligned DF
        common_cols = list(set(df_aligned.columns) & set(df_processed.columns))
        df_aligned[common_cols] = df_processed[common_cols]
        
        # Final feature selection (numerical columns + OHE columns)
        # Assuming your model was trained on these columns in this order:
        final_cols = list(input_df.select_dtypes(include=np.number).columns) + self.ohe_cols
        
        # Clean up and select the columns your model expects
        X_final = df_aligned.reindex(columns=final_cols, fill_value=0)
        
        return X_final

    def predict(self, X):
        # Predict the log price
        log_price_pred = model.predict(X)
        # Inverse transform to get the price in Rupees (₹)
        price_pred = np.expm1(log_price_pred)
        return price_pred[0]


# --- 3. Streamlit Interface ---
st.title("📱 Smartphone Price Predictor (INR)")

# Create an instance of the pipeline
pipeline = PredictPipeline(TRAINING_MEANS, OHE_COLUMNS)

# Input fields for required features
with st.form("prediction_form"):
    st.header("Enter Smartphone Specifications")
    
    # Example Required Inputs (Based on your high-correlation features)
    brand = st.selectbox("Brand", options=['Samsung', 'Apple', 'Xiaomi', 'Huawei', 'Other'])
    ram = st.number_input("RAM (GB)", min_value=1, max_value=24, value=8, step=1)
    rom = st.number_input("ROM/Storage (GB)", min_value=16, max_value=1024, value=128, step=16)
    proc_ghz = st.slider("Processor Speed (GHz)", min_value=1.5, max_value=3.5, value=2.5, step=0.1)
    
    # Example Categorical Inputs
    os = st.selectbox("Operating System (os)", options=['Android', 'iOS', 'Harmony'])
    charging_type = st.selectbox("Charging Type", options=['Fast', 'Regular', 'Wireless'])
    
    # Example Inputs for Imputation and Engineered Features
    battery_watt = st.number_input("Battery Watt (mAh)", min_value=2000, max_value=7000, value=4500, step=100)
    display_freq = st.number_input("Display Frequency (Hz, leave blank for mean)", value=None, min_value=60.0)
    
    submitted = st.form_submit_button("Predict Price")

    if submitted:
        # Create a single row DataFrame from user inputs
        input_data = {
            'brand': [brand], 'RAM': [ram], 'ROM': [rom], 'Processor_GHz': [proc_ghz],
            'os': [os], 'charging_type': [charging_type], 
            'battery_watt': [battery_watt], 'display_frequency': [display_freq],
            # Include all other columns your model needs, even if they're default 0/1
            # E.g., 'ppi': [400], 'NFC': [1], 'Dual_Sim': [1], etc. 
        }
        
        input_df = pd.DataFrame(input_data)
        
        # Run through the pipeline
        X_processed = pipeline.preprocess(input_df)
        
        # Get the prediction
        predicted_price = pipeline.predict(X_processed)
        
        st.success(f"Estimated Price: **₹{predicted_price:,.2f}** (with an average error of ±₹4,405)")