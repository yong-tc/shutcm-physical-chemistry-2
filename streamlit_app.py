import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from scipy import stats
import base64
from io import BytesIO

# ==================== 页面配置 ====================
st.set_page_config(page_title="蔗糖水解反应速率常数测定", layout="wide")
st.title("🍬 蔗糖转化反应速率常数测定")
st.markdown("根据旋光度随时间的变化，通过一级反应动力学方程计算反应速率常数 \(k\) 和半衰期 \(t_{1/2}\)。")

# ==================== 初始化 session_state ====================
if 'data' not in st.session_state:
    # 内置示例数据（从PDF提取）
    default_data = {
        "反应时间 (min)": [0, 5, 10, 15, 20, 25, 30, 40, 50],
        "旋光度 αt": [7.20, 6.10, 6.00, 5.50, 5.10, 4.65, 4.05, 3.45, 2.70]
    }
    st.session_state.data = pd.DataFrame(default_data)
    st.session_state.alpha_inf = -1.80
    st.session_state.k = None
    st.session_state.half_life = None
    st.session_state.fit_results = None

# ==================== 辅助函数 ====================
def calculate_kinetics(df, alpha_inf):
    """
    计算 αt - α∞, ln(αt-α∞), 线性拟合求 k
    返回: df (含新列), k (min⁻¹), half_life (min), r², 拟合直线参数
    """
    df = df.copy()
    df["αt - α∞"] = df["旋光度 αt"] - alpha_inf
    # 检查负值（取对数前必须为正）
    if (df["αt - α∞"] <= 0).any():
        st.error("存在 αt - α∞ ≤ 0 的数据，无法取对数，请检查 α∞ 是否正确。")
        return None, None, None, None, None
    df["ln(αt-α∞)"] = np.log(df["αt - α∞"])
    # 线性回归：ln(αt-α∞) ~ t
    x = df["反应时间 (min)"].values
    y = df["ln(αt-α∞)"].values
    slope, intercept, r_value, p_value, std_err = stats.linregress(x, y)
    k = -slope  # 一级反应速率常数
    half_life = np.log(2) / k
    r2 = r_value ** 2
    # 生成拟合线
    x_fit = np.linspace(x.min(), x.max(), 100)
    y_fit = slope * x_fit + intercept
    return df, k, half_life, r2, (x_fit, y_fit, slope, intercept)

# ==================== 侧边栏：数据输入 ====================
st.sidebar.header("📥 数据输入")
data_source = st.sidebar.radio("数据来源", ["使用示例数据", "手动编辑表格", "上传 CSV 文件"])

if data_source == "使用示例数据":
    df_input = st.session_state.data.copy()
elif data_source == "手动编辑表格":
    df_input = st.data_editor(
        st.session_state.data,
        num_rows="dynamic",
        use_container_width=True,
        column_config={
            "反应时间 (min)": st.column_config.NumberColumn("反应时间 (min)", min_value=0, step=1),
            "旋光度 αt": st.column_config.NumberColumn("旋光度 αt", format="%.2f")
        }
    )
else:
    uploaded = st.sidebar.file_uploader("上传 CSV (两列: 反应时间 (min), 旋光度 αt)", type="csv")
    if uploaded:
        df_input = pd.read_csv(uploaded)
        st.sidebar.dataframe(df_input)
    else:
        st.sidebar.info("请上传 CSV 文件")
        st.stop()

# 保存用户编辑的数据
st.session_state.data = df_input

# ==================== 参数设置 ====================
st.sidebar.header("⚙️ 实验参数")
alpha_inf = st.sidebar.number_input(
    "最终旋光度 α∞", 
    value=st.session_state.alpha_inf, 
    format="%.2f",
    help="蔗糖完全转化后的旋光度（通常为负值）"
)
st.session_state.alpha_inf = alpha_inf

# 显示原始数据表
st.subheader("📊 原始实验数据")
st.dataframe(df_input, use_container_width=True)

# ==================== 计算与绘图 ====================
if st.button("🔍 计算反应速率常数"):
    if df_input.empty or len(df_input) < 2:
        st.error("数据点不足，请至少提供两个时间点的数据")
    else:
        result = calculate_kinetics(df_input, alpha_inf)
        if result[0] is None:
            st.stop()
        df_calc, k, half_life, r2, (x_fit, y_fit, slope, intercept) = result
        
        # 显示计算结果表
        st.subheader("📈 计算数据（αt - α∞ 及对数）")
        st.dataframe(df_calc[["反应时间 (min)", "旋光度 αt", "αt - α∞", "ln(αt-α∞)"]], use_container_width=True)
        
        # 绘图：ln(αt-α∞) vs t
        fig = go.Figure()
        fig.add_trace(go.Scatter(
            x=df_calc["反应时间 (min)"],
            y=df_calc["ln(αt-α∞)"],
            mode='markers',
            name='实验点',
            marker=dict(color='blue', size=8)
        ))
        fig.add_trace(go.Scatter(
            x=x_fit, y=y_fit,
            mode='lines',
            name=f'拟合线 (k = {k:.4f} min⁻¹)',
            line=dict(color='red', width=2)
        ))
        fig.update_layout(
            title="蔗糖水解反应：ln(αt-α∞) 与时间的关系",
            xaxis_title="反应时间 (min)",
            yaxis_title="ln(αt-α∞)",
            legend=dict(x=0.05, y=0.95),
            width=700, height=500
        )
        st.plotly_chart(fig, use_container_width=True)
        
        # 显示动力学参数
        st.subheader("📊 反应动力学参数")
        col1, col2, col3 = st.columns(3)
        col1.metric("反应速率常数 k (min⁻¹)", f"{k:.4f}")
        col2.metric("半衰期 t₁/₂ (min)", f"{half_life:.2f}")
        col3.metric("线性相关系数 R²", f"{r2:.4f}")
        
        # 保存到 session_state
        st.session_state.k = k
        st.session_state.half_life = half_life
        st.session_state.fit_results = (df_calc, fig, k, half_life, r2, slope, intercept)
        
        st.success("计算完成！可继续生成 PDF 报告。")

# ==================== 报告生成 ====================
st.markdown("---")
st.subheader("🖨️ 生成实验报告（PDF）")
if st.button("📄 生成并打印报告"):
    if st.session_state.fit_results is None:
        st.warning("请先点击上方按钮进行计算")
    else:
        df_calc, fig, k, half_life, r2, slope, intercept = st.session_state.fit_results
        
        # 准备表格 HTML
        result_table = df_calc[["反应时间 (min)", "旋光度 αt", "αt - α∞", "ln(αt-α∞)"]].to_html(index=False)
        # 原始数据表
        original_table = st.session_state.data.to_html(index=False)
        # 图表 HTML
        fig_html = fig.to_html(full_html=False, include_plotlyjs='cdn')
        # 实验条件
        temp = st.sidebar.text_input("实验温度 (℃)", value="19")
        
        # 构建完整报告
        full_html = f"""
        <html>
        <head>
            <meta charset="UTF-8">
            <title>蔗糖水解反应速率常数测定报告</title>
            <style>
                body {{ font-family: 'SimHei', 'Microsoft YaHei', Arial, sans-serif; margin: 40px; }}
                h1 {{ color: #2c3e50; }}
                h2 {{ color: #34495e; border-bottom: 1px solid #ddd; }}
                table {{ border-collapse: collapse; width: 100%; margin-bottom: 20px; }}
                th, td {{ border: 1px solid #ddd; padding: 8px; text-align: center; }}
                th {{ background-color: #f2f2f2; }}
                .chart {{ margin: 30px 0; page-break-inside: avoid; break-inside: avoid; }}
                .info {{ margin: 20px 0; padding: 10px; background-color: #f9f9f9; border-left: 4px solid #2c3e50; }}
            </style>
            <script src="https://cdn.plot.ly/plotly-latest.min.js"></script>
        </head>
        <body>
            <h1>蔗糖水解反应速率常数测定实验报告</h1>
            <p>生成时间：{pd.Timestamp.now().strftime('%Y-%m-%d %H:%M:%S')}</p>
            <h2>1. 实验原始数据</h2>
            {original_table}
            <h2>2. 计算数据（αt - α∞ 及对数）</h2>
            {result_table}
            <div class="info">
                <strong>实验条件：</strong> 温度 {temp} ℃，α∞ = {alpha_inf}<br>
                <strong>线性拟合方程：</strong> ln(αt-α∞) = {slope:.4f} t + {intercept:.4f}<br>
                <strong>反应速率常数 k：</strong> {k:.4f} min⁻¹<br>
                <strong>半衰期 t₁/₂：</strong> {half_life:.2f} min<br>
                <strong>相关系数 R²：</strong> {r2:.4f}
            </div>
            <h2>3. ln(αt-α∞) 与时间的关系图</h2>
            <div class="chart">
                {fig_html}
            </div>
            <h2>4. 实验结论</h2>
            <p>蔗糖在酸催化下的水解反应为一级反应，ln(αt-α∞) 与 t 呈良好线性关系，速率常数 k = {k:.4f} min⁻¹，半衰期 t₁/₂ = {half_life:.2f} min。本实验结果符合一级反应动力学规律。</p>
            <script>
                window.onload = function() {{ window.print(); }};
            </script>
        </body>
        </html>
        """
        st.components.v1.html(full_html, height=0, scrolling=False)
        st.success("报告已生成，请在弹出的打印对话框中选择「另存为 PDF」")

# ==================== 数据导出 ====================
if st.session_state.fit_results is not None:
    st.subheader("💾 导出计算结果")
    df_calc = st.session_state.fit_results[0]
    csv = df_calc.to_csv(index=False).encode('utf-8')
    st.download_button(
        label="下载计算结果 CSV",
        data=csv,
        file_name="sucrose_hydrolysis_results.csv",
        mime="text/csv"
    )

# ==================== 实验原理说明 ====================
with st.expander("ℹ️ 实验原理及数据处理方法"):
    st.markdown(r"""
    **1. 反应原理**  
    蔗糖在酸催化下水解为葡萄糖和果糖：
    \[
    \mathrm{C_{12}H_{22}O_{11} + H_2O \xrightarrow{H^+} C_6H_{12}O_6 (葡萄糖) + C_6H_{12}O_6 (果糖)}
    \]
    水大量存在，反应可视为一级反应：\(-\frac{dc}{dt} = k c\)，积分得 \(\ln c = -kt + \ln c_0\)。

    **2. 旋光度与浓度的关系**  
    蔗糖、葡萄糖、果糖均为旋光性物质，且旋光度与浓度成正比。设反应起始旋光度 \(\alpha_0\)，完全转化后 \(\alpha_\infty\)，t 时刻 \(\alpha_t\)，则有：
    \[
    \ln(\alpha_t - \alpha_\infty) = -kt + \ln(\alpha_0 - \alpha_\infty)
    \]
    因此以 \(\ln(\alpha_t - \alpha_\infty)\) 对 t 作图，直线斜率即为 \(-k\)。

    **3. 数据处理步骤**  
    - 输入各时间点的旋光度 \(\alpha_t\) 及最终旋光度 \(\alpha_\infty\)。  
    - 程序自动计算 \(\alpha_t - \alpha_\infty\) 及自然对数。  
    - 进行线性回归，得到斜率 \(m\)，则 \(k = -m\)。  
    - 半衰期 \(t_{1/2} = \ln 2 / k\)。
    """)
