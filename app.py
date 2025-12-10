"""
BSC Enrollment Analysis - Streamlit Dashboard
Step 2: Interactive Web Application
"""

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from sklearn.linear_model import LinearRegression
import warnings
warnings.filterwarnings('ignore')

# Page configuration
st.set_page_config(
    page_title="BSC Enrollment Analysis",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
    <style>
    .main {
        padding: 0rem 1rem;
    }
    /* Metric styling for better visibility */
    .stMetric {
        background-color: rgba(255, 255, 255, 0.05);
        padding: 10px;
        border-radius: 5px;
        border: 1px solid rgba(255, 255, 255, 0.1);
    }
    /* Headers - visible on both light and dark backgrounds */
    h1 {
        color: #4A9EFF !important;
        font-weight: bold;
    }
    h2 {
        color: #6BB6FF !important;
        font-weight: bold;
    }
    h3 {
        color: #8CC8FF !important;
        font-weight: bold;
    }
    /* Ensure text is visible */
    .stMarkdown {
        color: #FFFFFF !important;
    }
    .stMarkdown p {
        color: #E0E0E0 !important;
    }
    /* Metric labels and values */
    [data-testid="stMetricLabel"] {
        color: #B0D4FF !important;
    }
    [data-testid="stMetricValue"] {
        color: #FFFFFF !important;
    }
    [data-testid="stMetricDelta"] {
        color: #90EE90 !important;
    }
    /* Table text */
    .dataframe {
        color: #E0E0E0 !important;
    }
    .reportview-container .markdown-text-container {
        font-family: 'Arial', sans-serif;
        color: #E0E0E0 !important;
    }
    /* Info boxes */
    .stInfo {
        background-color: rgba(41, 128, 185, 0.2);
        border-left: 4px solid #2980B9;
        color: #E0E0E0 !important;
    }
    /* Warning boxes */
    .stWarning {
        background-color: rgba(241, 196, 15, 0.2);
        border-left: 4px solid #F1C40F;
        color: #FFFFFF !important;
    }
    /* Success boxes */
    .stSuccess {
        background-color: rgba(46, 204, 113, 0.2);
        border-left: 4px solid #2ECC71;
        color: #FFFFFF !important;
    }
    </style>
    """, unsafe_allow_html=True)

@st.cache_data
def load_data(filepath):
    """Load and cache the data"""
    df = pd.read_excel(filepath)
    return df

@st.cache_data
def process_data(df):
    """Process and create derived columns"""
    # Clean data - use 'ID' column instead of 'Student ID'
    df = df.dropna(subset=['ID', 'Academic Year', 'Credit Hours'])
    df['Credit Hours'] = pd.to_numeric(df['Credit Hours'], errors='coerce')
    df['Age'] = pd.to_numeric(df['Age'], errors='coerce')
    
    # Create derived columns
    df['Enrollment Type'] = (
    df.groupby(['ID', 'Academic Year'])['Credit Hours']
      .transform('sum')
      .apply(lambda x: 'Full-Time' if x >= 12 else 'Part-Time')
)

    df['Age Group'] = df['Age'].apply(
        lambda x: 'Traditional' if x < 25 else 'Non-Traditional'
    )
    
    return df

@st.cache_data
def create_yearly_summary(df):
    """Create yearly summary dataframe"""
    yearly_data = []
    
    for year in sorted(df['Academic Year'].unique()):
        year_df = df[df['Academic Year'] == year]
        
        headcount = year_df['ID'].nunique()
        total_credit_hours = year_df['Credit Hours'].sum()
        
        # Count unique students for each category
        ft_count = year_df[year_df['Enrollment Type'] == 'Full-Time']['ID'].nunique()
        pt_count = year_df[year_df['Enrollment Type'] == 'Part-Time']['ID'].nunique()
        total_enrollments = headcount  # Use total headcount as denominator
        
        ft_percent = (ft_count / total_enrollments * 100) if total_enrollments > 0 else 0
        pt_percent = (pt_count / total_enrollments * 100) if total_enrollments > 0 else 0
        
        trad_count = year_df[year_df['Age Group'] == 'Traditional']['ID'].nunique()
        nontrad_count = year_df[year_df['Age Group'] == 'Non-Traditional']['ID'].nunique()
        age_total = headcount  # Use total headcount as denominator
        
        trad_percent = (trad_count / age_total * 100) if age_total > 0 else 0
        nontrad_percent = (nontrad_count / age_total * 100) if age_total > 0 else 0
        
        male_count = year_df[year_df['Gender'] == 'M']['ID'].nunique()
        female_count = year_df[year_df['Gender'] == 'F']['ID'].nunique()
        gender_total = headcount  # Use total headcount as denominator
        
        male_percent = (male_count / gender_total * 100) if gender_total > 0 else 0
        female_percent = (female_count / gender_total * 100) if gender_total > 0 else 0
        
        yearly_data.append({
            'Academic Year': year,
            'Student Headcount': headcount,
            'Total Credit Hours': int(total_credit_hours),
            'Full-Time Count': ft_count,
            'Part-Time Count': pt_count,
            'Full-Time %': round(ft_percent, 1),
            'Part-Time %': round(pt_percent, 1),
            'Traditional Count': trad_count,
            'Non-Traditional Count': nontrad_count,
            'Traditional %': round(trad_percent, 1),
            'Non-Traditional %': round(nontrad_percent, 1),
            'Male Count': male_count,
            'Female Count': female_count,
            'Male %': round(male_percent, 1),
            'Female %': round(female_percent, 1)
        })
    
    return pd.DataFrame(yearly_data)

def calculate_projections(yearly_summary):
    """Calculate credit hour projections"""
    credit_hours = yearly_summary['Total Credit Hours'].values
    X = np.arange(len(credit_hours)).reshape(-1, 1)
    y = credit_hours
    
    model = LinearRegression()
    model.fit(X, y)
    
    slope = model.coef_[0]
    intercept = model.intercept_
    r_squared = model.score(X, y)
    
    # Calculate growth rates using multiple methods for better accuracy
    growth_rates = []
    for i in range(1, len(credit_hours)):
        rate = ((credit_hours[i] - credit_hours[i-1]) / credit_hours[i-1]) * 100
        growth_rates.append(rate)
    
    # Method 1: Arithmetic mean (simple average) - can be biased with high variance
    arithmetic_mean = np.mean(growth_rates)
    
    # Method 2: Geometric mean (better for growth rates as they compound)
    # Convert percentages to multipliers, calculate geometric mean, convert back
    growth_multipliers = [1 + (rate / 100) for rate in growth_rates]
    geometric_mean = (np.prod(growth_multipliers) ** (1/len(growth_multipliers)) - 1) * 100
    
    # Method 3: CAGR (Compound Annual Growth Rate) - overall growth from first to last year
    # CAGR = ((Ending Value / Beginning Value)^(1/Number of Periods)) - 1
    if len(credit_hours) > 1 and credit_hours[0] > 0:
        num_periods = len(credit_hours) - 1
        cagr = ((credit_hours[-1] / credit_hours[0]) ** (1 / num_periods) - 1) * 100
    else:
        cagr = 0
    
    # Use geometric mean as it's most appropriate for growth rates (accounts for compounding)
    # Fallback to CAGR if geometric mean calculation fails
    avg_growth_rate = cagr if not np.isnan(cagr) else geometric_mean
    
    last_year_index = len(credit_hours)
    
    projections = {
        'slope': slope,
        'avg_growth_rate': avg_growth_rate,
        'r_squared': r_squared,
        '2025-26': int(model.predict([[last_year_index + 1]])[0]),
        '2026-27': int(model.predict([[last_year_index + 2]])[0]),
        '2027-28': int(model.predict([[last_year_index + 3]])[0]),
        '2028-29': int(model.predict([[last_year_index + 4]])[0]),
        '2029-30': 120000
    }
    
    return projections

def calculate_trend_metrics(values):
    """Calculate trend metrics for a series of values"""
    if len(values) < 2:
        return {
            'growth_rate': 0,
            'direction': '→',
            'total_change': 0,
            'total_change_pct': 0
        }
    
    first_value = values[0]
    last_value = values[-1]
    total_change = last_value - first_value
    total_change_pct = ((last_value / first_value) - 1) * 100 if first_value > 0 else 0
    
    # Calculate year-over-year growth rates
    growth_rates = []
    for i in range(1, len(values)):
        if values[i-1] > 0:
            rate = ((values[i] - values[i-1]) / values[i-1]) * 100
            growth_rates.append(rate)
    
    # Use geometric mean for average growth rate
    if len(growth_rates) > 0:
        growth_multipliers = [1 + (rate / 100) for rate in growth_rates]
        avg_growth_rate = (np.prod(growth_multipliers) ** (1/len(growth_multipliers)) - 1) * 100
    else:
        avg_growth_rate = 0
    
    # Determine direction
    if avg_growth_rate > 1:
        direction = '↑'
    elif avg_growth_rate < -1:
        direction = '↓'
    else:
        direction = '→'
    
    return {
        'growth_rate': avg_growth_rate,
        'direction': direction,
        'total_change': total_change,
        'total_change_pct': total_change_pct
    }

@st.cache_data
def calculate_new_enrollments(df):
    """Calculate new enrollments (new IDs) by year, grouped by Full-Time and Part-Time"""
    new_enrollments_data = []
    seen_ids = set()
    
    # Sort years to process chronologically
    sorted_years = sorted(df['Academic Year'].unique())
    
    for year in sorted_years:
        year_df = df[df['Academic Year'] == year]
        
        # Find new IDs (not seen in previous years)
        year_ids = set(year_df['ID'].unique())
        new_ids = year_ids - seen_ids
        
        # Update seen_ids for next iteration
        seen_ids.update(year_ids)
        
        if len(new_ids) > 0:
            # For each new student, determine their primary enrollment type
            # If they have any Full-Time enrollment, count as Full-Time, otherwise Part-Time
            new_ft_ids = set()
            new_pt_ids = set()
            
            for student_id in new_ids:
                student_enrollments = year_df[year_df['ID'] == student_id]
                # If student has any Full-Time enrollment, count as Full-Time
                if (student_enrollments['Enrollment Type'] == 'Full-Time').any():
                    new_ft_ids.add(student_id)
                else:
                    new_pt_ids.add(student_id)
            
            new_ft_count = len(new_ft_ids)
            new_pt_count = len(new_pt_ids)
            total_new = len(new_ids)
            
            new_enrollments_data.append({
                'Academic Year': year,
                'New Full-Time': new_ft_count,
                'New Part-Time': new_pt_count,
                'Total New Students': total_new
            })
        else:
            new_enrollments_data.append({
                'Academic Year': year,
                'New Full-Time': 0,
                'New Part-Time': 0,
                'Total New Students': 0
            })
    
    return pd.DataFrame(new_enrollments_data)

def main():
    """Main Streamlit application"""
    
    # Header
    st.title("📊 BSC Enrollment Analysis Dashboard")
    st.markdown("### Five-Year Trends & Strategic Projections (2020-2025)")
    st.markdown("---")
    
    # Sidebar
    st.sidebar.title("Navigation")
    page = st.sidebar.radio(
        "Select Analysis View:",
        ["🏠 Overview", "📈 Enrollment Trends", "👥 Demographics", 
         "🎯 Projections", "💡 Strategic Insights"]
    )
    
    st.sidebar.markdown("---")
    st.sidebar.info("**About this Dashboard**\n\nComprehensive analysis of BSC enrollment data covering 5 academic years with projections through 2029-30.")
    
    # Load data
    try:
        df = load_data('./data/Inst._Data_Analyst_pre-interview_activity_2025_Dec.xlsx')
        df = process_data(df)
        yearly_summary = create_yearly_summary(df)
        projections = calculate_projections(yearly_summary)
        new_enrollments = calculate_new_enrollments(df)
    except FileNotFoundError:
        st.error("❌ Data file not found! Please ensure 'Inst._Data_Analyst_preinterview_activity_2025_Dec.xlsx' is in the same directory.")
        st.stop()
    
    # Get latest year data
    latest_year = yearly_summary.iloc[-1]
    first_year = yearly_summary.iloc[0]
    
    # PAGE 1: OVERVIEW
    if page == "🏠 Overview":
        st.header("Executive Overview")
        
        # KPI Metrics
        col1, col2, col3, col4 = st.columns(4)
        first_year = yearly_summary.iloc[-2]
        with col1:
            st.metric(
                "Total Students (2024-25)",
                f"{latest_year['Student Headcount']:,}",
                f"{latest_year['Student Headcount'] - first_year['Student Headcount']:+,}"
            )
        
        with col2:
            st.metric(
                "Credit Hours (2024-25)",
                f"{latest_year['Total Credit Hours']:,}",
                f"{projections['avg_growth_rate']:.1f}% avg growth"
            )
        
        with col3:
            st.metric(
                "Full-Time Students",
                f"{latest_year['Full-Time %']:.1f}%",
                f"{latest_year['Full-Time Count']:,} students"
            )
        
        with col4:
            st.metric(
                "2029-30 Target",
                "120,000",
                "Credit Hours Goal"
            )
        
        st.markdown("---")
        
        # Main charts
        col1, col2 = st.columns(2)
        
        with col1:
            st.subheader("Student Headcount Trend")
            headcount_trend = calculate_trend_metrics(yearly_summary['Student Headcount'].values)
            fig = px.line(
                yearly_summary,
                x='Academic Year',
                y='Student Headcount',
                markers=True,
                title=f"5-Year Student Enrollment {headcount_trend['direction']} {headcount_trend['growth_rate']:.1f}% avg growth"
            )
            fig.update_traces(line_color='#2ca02c', line_width=3, marker_size=10)
            fig.update_layout(height=400, hovermode='x unified')
            # Add annotation for trend
            fig.add_annotation(
                x=yearly_summary['Academic Year'].iloc[-1],
                y=yearly_summary['Student Headcount'].iloc[-1],
                text=f"{headcount_trend['direction']} {headcount_trend['total_change']:+,} ({headcount_trend['total_change_pct']:+.1f}%)",
                showarrow=True,
                arrowhead=2,
                bgcolor="rgba(44, 160, 44, 0.8)",
                font=dict(color="white", size=10)
            )
            st.plotly_chart(fig, use_container_width=True)
        
        with col2:
            st.subheader("Total Credit Hours Trend")
            credit_trend = calculate_trend_metrics(yearly_summary['Total Credit Hours'].values)
            fig = px.line(
                yearly_summary,
                x='Academic Year',
                y='Total Credit Hours',
                markers=True,
                title=f"Credit Hour Production Trend {credit_trend['direction']} {credit_trend['growth_rate']:.1f}% avg growth"
            )
            fig.update_traces(line_color='#2ca02c', line_width=3, marker_size=10)
            fig.update_layout(height=400, hovermode='x unified')
            # Add annotation for trend
            fig.add_annotation(
                x=yearly_summary['Academic Year'].iloc[-1],
                y=yearly_summary['Total Credit Hours'].iloc[-1],
                text=f"{credit_trend['direction']} {credit_trend['total_change']:+,} ({credit_trend['total_change_pct']:+.1f}%)",
                showarrow=True,
                arrowhead=2,
                bgcolor="rgba(44, 160, 44, 0.8)",
                font=dict(color="white", size=10)
            )
            st.plotly_chart(fig, use_container_width=True)
        
        # Summary table
        st.subheader("Yearly Summary Data")
        st.dataframe(
            yearly_summary[['Academic Year', 'Student Headcount', 'Total Credit Hours', 
                           'Full-Time %', 'Part-Time %']],
            use_container_width=True
        )
        
        st.markdown("---")
        
        # New Enrollments Section
        st.subheader("📈 New Student Enrollments by Year")
        st.markdown("**New students joining each academic year (grouped by enrollment type)**")
        
        col1 = st.columns(1)[0]

        new_enrollments_data = new_enrollments.copy()[1:]
        
        with col1:
            # Bar chart for new enrollments
            fig = go.Figure()
            fig.add_trace(go.Bar(
                x=new_enrollments_data['Academic Year'],
                y=new_enrollments_data['New Full-Time'],
                name='New Full-Time Students',
                marker_color='#2ca02c'
            ))
            fig.add_trace(go.Bar(
                x=new_enrollments_data['Academic Year'],
                y=new_enrollments_data['New Part-Time'],
                name='New Part-Time Students',
                marker_color='#155724'
            ))
            fig.update_layout(
                barmode='group',
                height=400,
                xaxis_title="Academic Year",
                yaxis_title="Number of New Students",
                title="New Student Enrollments by Type",
                hovermode='x unified'
            )
            st.plotly_chart(fig, use_container_width=True)
        
        
        # Metrics and table
        col1, col2, col3, col4 = st.columns(4)
        
        latest_new = new_enrollments_data.iloc[-1]
        first_new = new_enrollments_data.iloc[-2]
        
        with col1:
            st.metric(
                "Latest Year New Students",
                f"{latest_new['Total New Students']:,}",
                f"{latest_new['Total New Students'] - first_new['Total New Students']:+,}"
            )
        
        with col2:
            st.metric(
                "Latest Year New FT",
                f"{latest_new['New Full-Time']:,}",
                f"{latest_new['New Full-Time'] - first_new['New Full-Time']:+,}"
            )
        
        with col3:
            st.metric(
                "Latest Year New PT",
                f"{latest_new['New Part-Time']:,}",
                f"{latest_new['New Part-Time'] - first_new['New Part-Time']:,}"
            )
        
        with col4:
            total_new_all_years = new_enrollments_data['Total New Students'].sum()
            st.metric(
                "Total New (4 Years)",
                f"{total_new_all_years:,}",
                "All years combined"
            )
        
        # Detailed table
        st.subheader("New Enrollments Breakdown")
        st.dataframe(
            new_enrollments_data,
            use_container_width=True,
            hide_index=True
        )
        
        # Insights
        avg_new_per_year = new_enrollments_data['Total New Students'].mean()
        ft_percentage_new = (new_enrollments_data['New Full-Time'].sum() / new_enrollments_data['Total New Students'].sum() * 100) if new_enrollments_data['Total New Students'].sum() > 0 else 0
        pt_percentage_new = (new_enrollments_data['New Part-Time'].sum() / new_enrollments_data['Total New Students'].sum() * 100) if new_enrollments_data['Total New Students'].sum() > 0 else 0
        
        st.info(f"""
        **New Enrollment Insights:**
        - Average new students per year: **{avg_new_per_year:,.0f}**
        - New Full-Time students: **{ft_percentage_new:.1f}%** of all new enrollments
        - New Part-Time students: **{pt_percentage_new:.1f}%** of all new enrollments
        - Total new students over 4 years: **{total_new_all_years:,}**
        
        **Strategic Note:** Tracking new enrollments helps identify recruitment effectiveness and enrollment trends separate from retention.
        """)
    
    # PAGE 2: ENROLLMENT TRENDS
    elif page == "📈 Enrollment Trends":
        st.header("Enrollment Analysis")
        
        # Full-Time vs Part-Time
        st.subheader("Full-Time vs Part-Time Distribution")
        
        # Trend line chart for counts
        col1, col2 = st.columns(2)
        
        with col1:
            st.markdown("#### Enrollment Count Trends")
            ft_trend = calculate_trend_metrics(yearly_summary['Full-Time Count'].values)
            pt_trend = calculate_trend_metrics(yearly_summary['Part-Time Count'].values)
            
            fig = go.Figure()
            fig.add_trace(go.Scatter(
                x=yearly_summary['Academic Year'],
                y=yearly_summary['Full-Time Count'],
                mode='lines+markers',
                name='Full-Time (≥12 hrs)',
                line=dict(color='#2ca02c', width=3),
                marker=dict(size=10)
            ))
            fig.add_trace(go.Scatter(
                x=yearly_summary['Academic Year'],
                y=yearly_summary['Part-Time Count'],
                mode='lines+markers',
                name='Part-Time (<12 hrs)',
                line=dict(color='#155724', width=3),
                marker=dict(size=10)
            ))
            fig.update_layout(
                height=400,
                xaxis_title="Academic Year",
                yaxis_title="Number of Students",
                title="Enrollment Type Trends Over Time",
                hovermode='x unified'
            )
            st.plotly_chart(fig, use_container_width=True)
            
            # Trend metrics
            col_ft, col_pt = st.columns(2)
            with col_ft:
                st.metric(
                    "Full-Time Trend",
                    f"{ft_trend['direction']} {ft_trend['growth_rate']:.1f}%",
                    f"{ft_trend['total_change']:+,} students"
                )
            with col_pt:
                st.metric(
                    "Part-Time Trend",
                    f"{pt_trend['direction']} {pt_trend['growth_rate']:.1f}%",
                    f"{pt_trend['total_change']:+,} students"
                )
        
        with col2:
            st.markdown("#### Composition View (Stacked)")
            fig = go.Figure()
            fig.add_trace(go.Bar(
                x=yearly_summary['Academic Year'],
                y=yearly_summary['Full-Time Count'],
                name='Full-Time (≥12 hrs)',
                marker_color='#2ca02c'
            ))
            fig.add_trace(go.Bar(
                x=yearly_summary['Academic Year'],
                y=yearly_summary['Part-Time Count'],
                name='Part-Time (<12 hrs)',
                marker_color='#155724'
            ))
            fig.update_layout(barmode='stack', height=400, xaxis_title="Academic Year", yaxis_title="Number of Students")
            st.plotly_chart(fig, use_container_width=True)
        
        st.markdown("---")
        
        # Percentage breakdown
        col1, col2 = st.columns(2)
        
        with col1:
            st.subheader("Enrollment Type Percentages")
            fig = px.line(
                yearly_summary,
                x='Academic Year',
                y=['Full-Time %', 'Part-Time %'],
                markers=True,
                title="Percentage Distribution Over Time"
            )
            fig.update_traces(line_width=3, marker_size=10)
            fig.update_layout(height=400, yaxis_title="Percentage (%)", hovermode='x unified')
            st.plotly_chart(fig, use_container_width=True)
        
        with col2:
            st.subheader("Enrollment Type Data Table")
            st.dataframe(
                yearly_summary[['Academic Year', 'Full-Time Count', 'Part-Time Count', 
                               'Full-Time %', 'Part-Time %']],
                use_container_width=True
            )
        
        # Key insights
        st.info(f"""
        **Key Insights:**
        - Current full-time enrollment: {latest_year['Full-Time %']:.1f}%
        - Full-time students generate more credit hours per capita
        - Strategy: Encourage part-time students to increase credit load
        """)
    
    # PAGE 3: TERM DISTRIBUTION
    elif page == "📅 Term Distribution":
        st.header("Enrollment Distribution by Term")
        
        # Check if Term column exists
        if 'Term Description' in df.columns:
            # Term distribution analysis
            st.subheader("Student Enrollment by Term")
            df['Term Description'] = df['Term Description'].str.split().str[0]
            # Create term summary
            term_summary = df.groupby(['Academic Year', 'Term Description']).agg({
                'ID': 'nunique',
                'Credit Hours': 'sum'
            }).reset_index()
            term_summary.columns = ['Academic Year', 'Term Description', 'Student Count', 'Total Credit Hours']
            
            # Term enrollment by year
            col1, col2 = st.columns(2)
            
            with col1:
                st.subheader("Students per Term by Year")
                fig = px.bar(
                    term_summary,
                    x='Academic Year',
                    y='Student Count',
                    color='Term Description',
                    title="Student Headcount by Term",
                    barmode='group'
                )
                fig.update_layout(height=400)
                st.plotly_chart(fig, use_container_width=True)
            
            with col2:
                st.subheader("Credit Hours per Term by Year")
                fig = px.bar(
                    term_summary,
                    x='Academic Year',
                    y='Total Credit Hours',
                    color='Term Description',
                    title="Credit Hours by Term",
                    barmode='group'
                )
                fig.update_layout(height=400)
                st.plotly_chart(fig, use_container_width=True)
            
            # Percentage distribution
            st.subheader("Term Distribution Percentage")
            
            # Calculate percentages
            term_pct = term_summary.copy()
            yearly_totals = term_pct.groupby('Academic Year')['Student Count'].transform('sum')
            term_pct['Percentage'] = (term_pct['Student Count'] / yearly_totals * 100).round(1)
            
            fig = px.bar(
                term_pct,
                x='Academic Year',
                y='Percentage',
                color='Term Description',
                title="Percentage of Students Enrolled per Term",
                barmode='stack',
                text='Percentage'
            )
            fig.update_traces(texttemplate='%{text:.1f}%', textposition='inside')
            fig.update_layout(height=400, yaxis_title="Percentage (%)")
            st.plotly_chart(fig, use_container_width=True)
            
            # Detailed table
            st.subheader("Term Breakdown by Year")
            
            # Pivot table for better readability
            pivot_students = term_summary.pivot(
                index='Academic Year',
                columns='Term Description',
                values='Student Count'
            ).fillna(0).astype(int)
            
            pivot_credits = term_summary.pivot(
                index='Academic Year',
                columns='Term Description',
                values='Total Credit Hours'
            ).fillna(0).astype(int)
            
            tab1, tab2 = st.tabs(["Students per Term", "Credit Hours per Term"])
            
            with tab1:
                st.dataframe(pivot_students, use_container_width=True)
            
            with tab2:
                st.dataframe(pivot_credits, use_container_width=True)
            
            # Term trends
            st.subheader("Term-over-Term Growth Analysis")
            
            # Calculate term growth
            for term in term_summary['Term Description'].unique():
                term_data = term_summary[term_summary['Term Description'] == term].sort_values('Academic Year')
                if len(term_data) > 1:
                    first_year = term_data.iloc[0]
                    last_year = term_data.iloc[-1]
                    growth = last_year['Student Count'] - first_year['Student Count']
                    growth_pct = (growth / first_year['Student Count'] * 100) if first_year['Student Count'] > 0 else 0
                    
                    col1, col2, col3 = st.columns(3)
                    with col1:
                        st.metric(f"{term} - First Year", f"{first_year['Student Count']:,}")
                    with col2:
                        st.metric(f"{term} - Latest Year", f"{last_year['Student Count']:,}")
                    with col3:
                        st.metric(f"{term} - 5-Year Change", f"{growth:+,}", f"{growth_pct:+.1f}%")
            
            # Insights
            st.markdown("---")
            st.subheader("📊 Term Distribution Insights")
            
            # Find most popular term
            latest_year_terms = term_summary[term_summary['Academic Year'] == term_summary['Academic Year'].max()]
            most_popular_term = latest_year_terms.loc[latest_year_terms['Student Count'].idxmax(), 'Term Description']
            most_popular_count = latest_year_terms['Student Count'].max()
            
            st.info(f"""
            **Key Findings:**
            - Most popular term: **{most_popular_term}** with {most_popular_count:,} students
            - Term distribution shows enrollment patterns across the academic year
            - Understanding term preferences helps with resource allocation and scheduling
            
            **Recommendations:**
            - Expand course offerings in high-demand terms
            - Consider incentives for enrollment in underutilized terms
            - Balance faculty workload across all terms
            - Develop year-round enrollment strategy to maximize facility utilization
            """)
            
        else:
            st.warning("⚠️ No 'Term Description' column found in the dataset. Term distribution analysis requires a column named 'Term Description  '.")
            st.info("If your data has term information under a different column name, please update the data or column mapping.")
    
    # PAGE 4: DEMOGRAPHICS
    elif page == "👥 Demographics":
        st.header("Demographic Analysis")
        
        tab1, tab2, tab3, tab4, tab5 = st.tabs(["Age Distribution", "Gender Distribution", "Ethnic Distribution", "Enrollment Type by Demographics", "Credit Hours by Demographics"])
        
        with tab1:
            st.subheader("Traditional vs Non-Traditional Students")
            
            # Trend line chart
            trad_trend = calculate_trend_metrics(yearly_summary['Traditional Count'].values)
            nontrad_trend = calculate_trend_metrics(yearly_summary['Non-Traditional Count'].values)
            
            col1, col2 = st.columns(2)
            
            with col1:
                st.markdown("#### Age Group Trends Over Time")
                fig = go.Figure()
                fig.add_trace(go.Scatter(
                    x=yearly_summary['Academic Year'],
                    y=yearly_summary['Traditional Count'],
                    mode='lines+markers',
                    name='Traditional (<25)',
                    line=dict(color='#2ca02c', width=3),
                    marker=dict(size=10)
                ))
                fig.add_trace(go.Scatter(
                    x=yearly_summary['Academic Year'],
                    y=yearly_summary['Non-Traditional Count'],
                    mode='lines+markers',
                    name='Non-Traditional (≥25)',
                    line=dict(color='#155724', width=3),
                    marker=dict(size=10)
                ))
                fig.update_layout(
                    height=400,
                    xaxis_title="Academic Year",
                    yaxis_title="Number of Students",
                    title="Age Group Enrollment Trends",
                    hovermode='x unified'
                )
                st.plotly_chart(fig, use_container_width=True)
            
            with col2:
                st.markdown("#### Comparison View")
                fig = go.Figure()
                fig.add_trace(go.Bar(
                    x=yearly_summary['Academic Year'],
                    y=yearly_summary['Traditional Count'],
                    name='Traditional (<25)',
                    marker_color='#2ca02c'
                ))
                fig.add_trace(go.Bar(
                    x=yearly_summary['Academic Year'],
                    y=yearly_summary['Non-Traditional Count'],
                    name='Non-Traditional (≥25)',
                    marker_color='#155724'
                ))
                fig.update_layout(barmode='group', height=400, xaxis_title="Academic Year", yaxis_title="Number of Students")
                st.plotly_chart(fig, use_container_width=True)
            
            # Percentage trend
            st.markdown("#### Percentage Distribution Trends")
            fig = px.line(
                yearly_summary,
                x='Academic Year',
                y=['Traditional %', 'Non-Traditional %'],
                markers=True,
                title="Age Group Percentage Trends"
            )
            fig.update_traces(line_width=3, marker_size=10)
            fig.update_layout(height=350, yaxis_title="Percentage (%)", hovermode='x unified')
            st.plotly_chart(fig, use_container_width=True)
            
            col1, col2 = st.columns(2)
            
            with col1:
                st.metric(
                    "Traditional Students",
                    f"{latest_year['Traditional %']:.1f}%",
                    f"{trad_trend['direction']} {trad_trend['growth_rate']:.1f}% avg ({trad_trend['total_change']:+,} total)"
                )
            
            with col2:
                st.metric(
                    "Non-Traditional Students",
                    f"{latest_year['Non-Traditional %']:.1f}%",
                    f"{nontrad_trend['direction']} {nontrad_trend['growth_rate']:.1f}% avg ({nontrad_trend['total_change']:+,} total)"
                )
            
            st.dataframe(
                yearly_summary[['Academic Year', 'Traditional Count', 'Non-Traditional Count',
                               'Traditional %', 'Non-Traditional %']],
                use_container_width=True
            )
        
        with tab2:
            st.subheader("Gender Distribution by Year")
            
            # Trend line chart
            male_trend = calculate_trend_metrics(yearly_summary['Male Count'].values)
            female_trend = calculate_trend_metrics(yearly_summary['Female Count'].values)
            
            col1, col2 = st.columns(2)
            
            with col1:
                st.markdown("#### Gender Trends Over Time")
                fig = go.Figure()
                fig.add_trace(go.Scatter(
                    x=yearly_summary['Academic Year'],
                    y=yearly_summary['Male Count'],
                    mode='lines+markers',
                    name='Male',
                    line=dict(color='#2ca02c', width=3),
                    marker=dict(size=10)
                ))
                fig.add_trace(go.Scatter(
                    x=yearly_summary['Academic Year'],
                    y=yearly_summary['Female Count'],
                    mode='lines+markers',
                    name='Female',
                    line=dict(color='#155724', width=3),
                    marker=dict(size=10)
                ))
                fig.update_layout(
                    height=400,
                    xaxis_title="Academic Year",
                    yaxis_title="Number of Students",
                    title="Gender Distribution Trends",
                    hovermode='x unified'
                )
                st.plotly_chart(fig, use_container_width=True)
            
            with col2:
                st.markdown("#### Comparison View")
                fig = go.Figure()
                fig.add_trace(go.Bar(
                    x=yearly_summary['Academic Year'],
                    y=yearly_summary['Male Count'],
                    name='Male',
                    marker_color='#2ca02c'
                ))
                fig.add_trace(go.Bar(
                    x=yearly_summary['Academic Year'],
                    y=yearly_summary['Female Count'],
                    name='Female',
                    marker_color='#155724'
                ))
                fig.update_layout(barmode='group', height=400, xaxis_title="Academic Year", yaxis_title="Number of Students")
                st.plotly_chart(fig, use_container_width=True)
            
            # Percentage trend
            st.markdown("#### Percentage Distribution Trends")
            fig = px.line(
                yearly_summary,
                x='Academic Year',
                y=['Male %', 'Female %'],
                markers=True,
                title="Gender Percentage Trends"
            )
            fig.update_traces(line_width=3, marker_size=10)
            fig.update_layout(height=350, yaxis_title="Percentage (%)", hovermode='x unified')
            st.plotly_chart(fig, use_container_width=True)
            
            col1, col2 = st.columns(2)
            
            with col1:
                st.metric(
                    "Male Students",
                    f"{latest_year['Male %']:.1f}%",
                    f"{male_trend['direction']} {male_trend['growth_rate']:.1f}% avg ({male_trend['total_change']:+,} total)"
                )
            
            with col2:
                st.metric(
                    "Female Students",
                    f"{latest_year['Female %']:.1f}%",
                    f"{female_trend['direction']} {female_trend['growth_rate']:.1f}% avg ({female_trend['total_change']:+,} total)"
                )
            
            st.dataframe(
                yearly_summary[['Academic Year', 'Male Count', 'Female Count',
                               'Male %', 'Female %']],
                use_container_width=True
            )
        
        with tab3:
            st.subheader("Ethnic Distribution Analysis")
            
            # Check if Ethnic Descr column exists
            if 'Ethnic Descr' in df.columns:
                # Current year ethnic distribution - exclude NS category
                current_year_data = df[(df['Academic Year'] == latest_year['Academic Year']) & (df['Ethnic Descr'] != 'NS')]
                
                # Ethnic breakdown - count unique students
                ethnic_counts = current_year_data.groupby('Ethnic Descr')['ID'].nunique().reset_index()
                ethnic_counts.columns = ['Ethnicity', 'Count']
                ethnic_counts['Percentage'] = (ethnic_counts['Count'] / ethnic_counts['Count'].sum() * 100).round(1)
                
                col1, col2 = st.columns(2)
                
                with col1:
                    st.subheader(f"Current Year ({latest_year['Academic Year']}) Distribution")
                    
                    # Pie chart for current year
                    fig = px.pie(
                        ethnic_counts,
                        values='Count',
                        names='Ethnicity',
                        title="Ethnic Distribution (Current Year)",
                        hole=0.4
                    )
                    fig.update_traces(textposition='inside', textinfo='percent+label')
                    fig.update_layout(height=400)
                    st.plotly_chart(fig)
                
                with col2:
                    st.subheader("Student Counts by Ethnicity")
                    st.dataframe(ethnic_counts, use_container_width=True, hide_index=True)
                
                # Trend over years
                st.subheader("Ethnic Distribution Trends (5 Years)")
                
                # Get ethnic distribution by year - exclude NS category, count unique students
                ethnic_by_year = df[df['Ethnic Descr'] != 'NS'].groupby(['Academic Year', 'Ethnic Descr'])['ID'].nunique().reset_index(name='Count')
                
                # Line chart showing trends
                fig = px.line(
                    ethnic_by_year,
                    x='Academic Year',
                    y='Count',
                    color='Ethnic Descr',
                    markers=True,
                    title="Student Count by Ethnicity Over Time"
                )
                fig.update_layout(height=500, xaxis_title="Academic Year", yaxis_title="Number of Students")
                st.plotly_chart(fig, use_container_width=True)
                
                # # Stacked area chart for composition
                # st.subheader("Ethnic Composition Over Time")
                
                # # Calculate percentages by year
                # ethnic_pct_by_year = ethnic_by_year.copy()
                # year_totals = ethnic_pct_by_year.groupby('Academic Year')['Count'].transform('sum')
                # ethnic_pct_by_year['Percentage'] = (ethnic_pct_by_year['Count'] / year_totals * 100).round(1)
                
                # fig = px.area(
                #     ethnic_pct_by_year,
                #     x='Academic Year',
                #     y='Percentage',
                #     color='Ethnic Descr',
                #     title="Percentage Distribution by Ethnicity"
                # )
                # fig.update_layout(height=400, yaxis_title="Percentage (%)")
                # st.plotly_chart(fig, use_container_width=True)
                
                # Detailed table
                st.subheader("Detailed Ethnic Breakdown by Year")
                pivot_ethnic = ethnic_by_year.pivot(
                    index='Academic Year',
                    columns='Ethnic Descr',
                    values='Count'
                ).fillna(0).astype(int)
                # Drop NS column if it exists (shouldn't, but just in case)
                if 'NS' in pivot_ethnic.columns:
                    pivot_ethnic = pivot_ethnic.drop(columns=['NS'])
                st.dataframe(pivot_ethnic, use_container_width=True)
                
                # Key insights
                most_represented = ethnic_counts.iloc[0]
                total_ethnicities = len(ethnic_counts)
                
                st.info(f"""
                **Key Insights:**
                - Most represented group: **{most_represented['Ethnicity']}** ({most_represented['Percentage']:.1f}%)
                - Total ethnic categories: {total_ethnicities}
                - Diversity trends visible over 5-year period
                
                **Strategic Implications:**
                - Monitor diversity and inclusion metrics
                - Tailor support services to diverse student needs
                - Develop culturally responsive programming
                - Track success rates across demographic groups
                """)
                
            else:
                st.warning("⚠️ No 'Ethnic Descr' column found in the dataset.")
                st.info("If your data has ethnicity information under a different column name, please update the data or column mapping.")
        
        with tab4:
            st.subheader("Full-Time vs Part-Time Distribution by Demographics")
            st.markdown("Analyze enrollment type (Full-Time vs Part-Time) trends across different demographic groups")
            
            # Age Group Analysis
            st.markdown("---")
            st.markdown("### 📊 Enrollment Type by Age Group")
            
            # Calculate FT/PT by age group over time
            age_enrollment = df.groupby(['Academic Year', 'Age Group', 'Enrollment Type'])['ID'].nunique().reset_index(name='Count')
            
            col1, col2 = st.columns(2)
            
            with col1:
                st.markdown("#### Full-Time vs Part-Time by Age Group Over Time")
                st.markdown("*💡 **Color** = Enrollment Type | **Line Style** = Age Group*")
                fig = go.Figure()
                
                # Define consistent colors: Green for Full-Time, Orange for Part-Time
                color_map = {'Full-Time': '#2ca02c', 'Part-Time': '#FF8C00'}
                
                for age_group in df['Age Group'].unique():
                    for enroll_type in ['Full-Time', 'Part-Time']:
                        data = age_enrollment[(age_enrollment['Age Group'] == age_group) & 
                                             (age_enrollment['Enrollment Type'] == enroll_type)]
                        if len(data) > 0:
                            color = color_map[enroll_type]
                            # Use solid line for Traditional, dashed for Non-Traditional
                            line_style = 'solid' if age_group == 'Traditional' else 'dash'
                            fig.add_trace(go.Scatter(
                                x=data['Academic Year'],
                                y=data['Count'],
                                mode='lines+markers',
                                name=f'{age_group} - {enroll_type}',
                                line=dict(color=color, width=3, dash=line_style),
                                marker=dict(size=10, symbol='circle' if age_group == 'Traditional' else 'square')
                            ))
                
                fig.update_layout(
                    height=400,
                    xaxis_title="Academic Year",
                    yaxis_title="Number of Students",
                    title="Enrollment Type Trends by Age Group",
                    hovermode='x unified'
                )
                st.plotly_chart(fig, use_container_width=True)
            
            with col2:
                st.markdown("#### Stacked View by Age Group")
                st.markdown("*💡 **Green** = Full-Time | **Orange** = Part-Time*")
                # Create pivot for stacked bar chart
                age_pivot = age_enrollment.pivot_table(
                    index='Academic Year',
                    columns=['Age Group', 'Enrollment Type'],
                    values='Count',
                    fill_value=0
                ).reset_index()
                
                fig = go.Figure()
                
                # Traditional Full-Time - Dark Green
                if ('Traditional', 'Full-Time') in age_pivot.columns:
                    fig.add_trace(go.Bar(
                        x=age_pivot['Academic Year'],
                        y=age_pivot[('Traditional', 'Full-Time')],
                        name='Traditional - Full-Time',
                        marker_color='#2ca02c'
                    ))
                
                # Traditional Part-Time - Orange
                if ('Traditional', 'Part-Time') in age_pivot.columns:
                    fig.add_trace(go.Bar(
                        x=age_pivot['Academic Year'],
                        y=age_pivot[('Traditional', 'Part-Time')],
                        name='Traditional - Part-Time',
                        marker_color='#FF8C00'
                    ))
                
                # Non-Traditional Full-Time - Light Green
                if ('Non-Traditional', 'Full-Time') in age_pivot.columns:
                    fig.add_trace(go.Bar(
                        x=age_pivot['Academic Year'],
                        y=age_pivot[('Non-Traditional', 'Full-Time')],
                        name='Non-Traditional - Full-Time',
                        marker_color='#90EE90'
                    ))
                
                # Non-Traditional Part-Time - Light Orange
                if ('Non-Traditional', 'Part-Time') in age_pivot.columns:
                    fig.add_trace(go.Bar(
                        x=age_pivot['Academic Year'],
                        y=age_pivot[('Non-Traditional', 'Part-Time')],
                        name='Non-Traditional - Part-Time',
                        marker_color='#FFA500'
                    ))
                
                fig.update_layout(
                    barmode='stack',
                    height=400,
                    xaxis_title="Academic Year",
                    yaxis_title="Number of Students",
                    title="Enrollment Type Composition by Age Group"
                )
                st.plotly_chart(fig, use_container_width=True)
            
            # # Percentage breakdown by age group
            # st.markdown("#### Percentage Distribution by Age Group")
            # age_pct_data = []
            # for year in sorted(df['Academic Year'].unique()):
            #     year_data = df[df['Academic Year'] == year]
            #     for age_group in df['Age Group'].unique():
            #         age_year_data = year_data[year_data['Age Group'] == age_group]
            #         total = age_year_data['ID'].nunique()
            #         if total > 0:
            #             ft_count = age_year_data[age_year_data['Enrollment Type'] == 'Full-Time']['ID'].nunique()
            #             pt_count = age_year_data[age_year_data['Enrollment Type'] == 'Part-Time']['ID'].nunique()
            #             age_pct_data.append({
            #                 'Academic Year': year,
            #                 'Age Group': age_group,
            #                 'Full-Time %': round((ft_count / total) * 100, 1),
            #                 'Part-Time %': round((pt_count / total) * 100, 1)
            #             })
            
            # age_pct_df = pd.DataFrame(age_pct_data)
            
            # fig = go.Figure()
            
            # # Create separate traces for each combination with consistent colors
            # for age_group in age_pct_df['Age Group'].unique():
            #     age_data = age_pct_df[age_pct_df['Age Group'] == age_group]
            #     line_style = 'solid' if age_group == 'Traditional' else 'dash'
            #     marker_symbol = 'circle' if age_group == 'Traditional' else 'square'
                
            #     # Full-Time percentage - Green
            #     fig.add_trace(go.Scatter(
            #         x=age_data['Academic Year'],
            #         y=age_data['Full-Time %'],
            #         mode='lines+markers',
            #         name=f'{age_group} - Full-Time %',
            #         line=dict(color='#2ca02c', width=3, dash=line_style),
            #         marker=dict(size=10, symbol=marker_symbol)
            #     ))
                
            #     # Part-Time percentage - Orange
            #     fig.add_trace(go.Scatter(
            #         x=age_data['Academic Year'],
            #         y=age_data['Part-Time %'],
            #         mode='lines+markers',
            #         name=f'{age_group} - Part-Time %',
            #         line=dict(color='#FF8C00', width=3, dash=line_style),
            #         marker=dict(size=10, symbol=marker_symbol)
            #     ))
            
            # fig.update_layout(
            #     height=400,
            #     xaxis_title="Academic Year",
            #     yaxis_title="Percentage (%)",
            #     title="Enrollment Type Percentage by Age Group Over Time",
            #     hovermode='x unified'
            # )
            # st.plotly_chart(fig, use_container_width=True)
            
            # Summary table
            st.markdown("#### Detailed Breakdown by Age Group")
            age_summary_table = age_enrollment.pivot_table(
                index=['Academic Year', 'Age Group'],
                columns='Enrollment Type',
                values='Count',
                fill_value=0
            ).reset_index()
            age_summary_table['Total'] = age_summary_table['Full-Time'] + age_summary_table['Part-Time']
            age_summary_table['FT %'] = (age_summary_table['Full-Time'] / age_summary_table['Total'] * 100).round(1)
            age_summary_table['PT %'] = (age_summary_table['Part-Time'] / age_summary_table['Total'] * 100).round(1)
            st.dataframe(age_summary_table, use_container_width=True)
            
            # Gender Analysis
            st.markdown("---")
            st.markdown("### 👥 Enrollment Type by Gender")
            
            # Calculate FT/PT by gender over time
            gender_enrollment = df.groupby(['Academic Year', 'Gender', 'Enrollment Type'])['ID'].nunique().reset_index(name='Count')
            
            col1, col2 = st.columns(2)
            
            with col1:
                st.markdown("#### Full-Time vs Part-Time by Gender Over Time")
                st.markdown("*💡 **Color** = Enrollment Type | **Line Style** = Gender*")
                fig = go.Figure()
                
                # Define consistent colors: Green for Full-Time, Orange for Part-Time
                color_map = {'Full-Time': '#2ca02c', 'Part-Time': '#FF8C00'}
                
                for gender in df['Gender'].unique():
                    for enroll_type in ['Full-Time', 'Part-Time']:
                        data = gender_enrollment[(gender_enrollment['Gender'] == gender) & 
                                                (gender_enrollment['Enrollment Type'] == enroll_type)]
                        if len(data) > 0:
                            color = color_map[enroll_type]
                            # Use solid line for Male, dashed for Female
                            line_style = 'solid' if gender == 'M' else 'dash'
                            gender_name = 'Male' if gender == 'M' else 'Female'
                            fig.add_trace(go.Scatter(
                                x=data['Academic Year'],
                                y=data['Count'],
                                mode='lines+markers',
                                name=f'{gender_name} - {enroll_type}',
                                line=dict(color=color, width=3, dash=line_style),
                                marker=dict(size=10, symbol='circle' if gender == 'M' else 'square')
                            ))
                
                fig.update_layout(
                    height=400,
                    xaxis_title="Academic Year",
                    yaxis_title="Number of Students",
                    title="Enrollment Type Trends by Gender",
                    hovermode='x unified'
                )
                st.plotly_chart(fig, use_container_width=True)
            
            with col2:
                st.markdown("#### Stacked View by Gender")
                st.markdown("*💡 **Green** = Full-Time | **Orange** = Part-Time*")
                gender_pivot = gender_enrollment.pivot_table(
                    index='Academic Year',
                    columns=['Gender', 'Enrollment Type'],
                    values='Count',
                    fill_value=0
                ).reset_index()
                
                fig = go.Figure()
                
                # Male Full-Time - Dark Green
                if ('M', 'Full-Time') in gender_pivot.columns:
                    fig.add_trace(go.Bar(
                        x=gender_pivot['Academic Year'],
                        y=gender_pivot[('M', 'Full-Time')],
                        name='Male - Full-Time',
                        marker_color='#2ca02c'
                    ))
                
                # Male Part-Time - Orange
                if ('M', 'Part-Time') in gender_pivot.columns:
                    fig.add_trace(go.Bar(
                        x=gender_pivot['Academic Year'],
                        y=gender_pivot[('M', 'Part-Time')],
                        name='Male - Part-Time',
                        marker_color='#FF8C00'
                    ))
                
                # Female Full-Time - Light Green
                if ('F', 'Full-Time') in gender_pivot.columns:
                    fig.add_trace(go.Bar(
                        x=gender_pivot['Academic Year'],
                        y=gender_pivot[('F', 'Full-Time')],
                        name='Female - Full-Time',
                        marker_color='#90EE90'
                    ))
                
                # Female Part-Time - Light Orange
                if ('F', 'Part-Time') in gender_pivot.columns:
                    fig.add_trace(go.Bar(
                        x=gender_pivot['Academic Year'],
                        y=gender_pivot[('F', 'Part-Time')],
                        name='Female - Part-Time',
                        marker_color='#FFA500'
                    ))
                
                fig.update_layout(
                    barmode='stack',
                    height=400,
                    xaxis_title="Academic Year",
                    yaxis_title="Number of Students",
                    title="Enrollment Type Composition by Gender"
                )
                st.plotly_chart(fig, use_container_width=True)
            
            # # Percentage breakdown by gender
            # st.markdown("#### Percentage Distribution by Gender")
            # gender_pct_data = []
            # for year in sorted(df['Academic Year'].unique()):
            #     year_data = df[df['Academic Year'] == year]
            #     for gender in df['Gender'].unique():
            #         gender_year_data = year_data[year_data['Gender'] == gender]
            #         total = gender_year_data['ID'].nunique()
            #         if total > 0:
            #             ft_count = gender_year_data[gender_year_data['Enrollment Type'] == 'Full-Time']['ID'].nunique()
            #             pt_count = gender_year_data[gender_year_data['Enrollment Type'] == 'Part-Time']['ID'].nunique()
            #             gender_pct_data.append({
            #                 'Academic Year': year,
            #                 'Gender': gender,
            #                 'Full-Time %': round((ft_count / total) * 100, 1),
            #                 'Part-Time %': round((pt_count / total) * 100, 1)
            #             })
            
            # gender_pct_df = pd.DataFrame(gender_pct_data)
            
            # fig = go.Figure()
            
            # # Create separate traces for each combination with consistent colors
            # for gender in gender_pct_df['Gender'].unique():
            #     gender_data = gender_pct_df[gender_pct_df['Gender'] == gender]
            #     line_style = 'solid' if gender == 'M' else 'dash'
            #     marker_symbol = 'circle' if gender == 'M' else 'square'
            #     gender_name = 'Male' if gender == 'M' else 'Female'
                
            #     # Full-Time percentage - Green
            #     fig.add_trace(go.Scatter(
            #         x=gender_data['Academic Year'],
            #         y=gender_data['Full-Time %'],
            #         mode='lines+markers',
            #         name=f'{gender_name} - Full-Time %',
            #         line=dict(color='#2ca02c', width=3, dash=line_style),
            #         marker=dict(size=10, symbol=marker_symbol)
            #     ))
                
            #     # Part-Time percentage - Orange
            #     fig.add_trace(go.Scatter(
            #         x=gender_data['Academic Year'],
            #         y=gender_data['Part-Time %'],
            #         mode='lines+markers',
            #         name=f'{gender_name} - Part-Time %',
            #         line=dict(color='#FF8C00', width=3, dash=line_style),
            #         marker=dict(size=10, symbol=marker_symbol)
            #     ))
            
            # fig.update_layout(
            #     height=400,
            #     xaxis_title="Academic Year",
            #     yaxis_title="Percentage (%)",
            #     title="Enrollment Type Percentage by Gender Over Time",
            #     hovermode='x unified'
            # )
            # st.plotly_chart(fig, use_container_width=True)
            
            # Summary table
            st.markdown("#### Detailed Breakdown by Gender")
            gender_summary_table = gender_enrollment.pivot_table(
                index=['Academic Year', 'Gender'],
                columns='Enrollment Type',
                values='Count',
                fill_value=0
            ).reset_index()
            gender_summary_table['Total'] = gender_summary_table['Full-Time'] + gender_summary_table['Part-Time']
            gender_summary_table['FT %'] = (gender_summary_table['Full-Time'] / gender_summary_table['Total'] * 100).round(1)
            gender_summary_table['PT %'] = (gender_summary_table['Part-Time'] / gender_summary_table['Total'] * 100).round(1)
            st.dataframe(gender_summary_table, use_container_width=True)
           
            # Key Insights
            st.markdown("---")
            st.markdown("### 💡 Key Insights")
            
            # Calculate some summary statistics
            latest_data = df[df['Academic Year'] == latest_year['Academic Year']]
            
            # Age group insights
            trad_ft_pct = (latest_data[(latest_data['Age Group'] == 'Traditional') & 
                                      (latest_data['Enrollment Type'] == 'Full-Time')]['ID'].nunique() / 
                          latest_data[latest_data['Age Group'] == 'Traditional']['ID'].nunique() * 100) if latest_data[latest_data['Age Group'] == 'Traditional']['ID'].nunique() > 0 else 0
            
            nontrad_ft_pct = (latest_data[(latest_data['Age Group'] == 'Non-Traditional') & 
                                         (latest_data['Enrollment Type'] == 'Full-Time')]['ID'].nunique() / 
                             latest_data[latest_data['Age Group'] == 'Non-Traditional']['ID'].nunique() * 100) if latest_data[latest_data['Age Group'] == 'Non-Traditional']['ID'].nunique() > 0 else 0
            
            # Gender insights
            male_ft_pct = (latest_data[(latest_data['Gender'] == 'M') & 
                                      (latest_data['Enrollment Type'] == 'Full-Time')]['ID'].nunique() / 
                          latest_data[latest_data['Gender'] == 'M']['ID'].nunique() * 100) if latest_data[latest_data['Gender'] == 'M']['ID'].nunique() > 0 else 0
            
            female_ft_pct = (latest_data[(latest_data['Gender'] == 'F') & 
                                        (latest_data['Enrollment Type'] == 'Full-Time')]['ID'].nunique() / 
                            latest_data[latest_data['Gender'] == 'F']['ID'].nunique() * 100) if latest_data[latest_data['Gender'] == 'F']['ID'].nunique() > 0 else 0
            
            col1, col2, col3 = st.columns(3)
            
            with col1:
                st.metric("Traditional FT %", f"{trad_ft_pct:.1f}%")
                st.metric("Non-Traditional FT %", f"{nontrad_ft_pct:.1f}%")
            
            with col2:
                st.metric("Male FT %", f"{male_ft_pct:.1f}%")
                st.metric("Female FT %", f"{female_ft_pct:.1f}%")
            
            with col3:
                overall_ft_pct = latest_year['Full-Time %']
                st.metric("Overall FT %", f"{overall_ft_pct:.1f}%")
            
            st.info(f"""
            **Strategic Observations:**
            - Traditional students are {'more' if trad_ft_pct > nontrad_ft_pct else 'less'} likely to enroll full-time ({trad_ft_pct:.1f}% vs {nontrad_ft_pct:.1f}%)
            - Gender differences in enrollment type: Male {male_ft_pct:.1f}% FT vs Female {female_ft_pct:.1f}% FT
            - Understanding these patterns helps target interventions to increase full-time enrollment
            - Part-time students may benefit from support to transition to full-time status
            """)
        
        with tab5:
            st.subheader("Credit Hours by Demographics")
            
            # Enrollment Type and Credit Hours
            st.markdown("### Credit Hours by Enrollment Type")
            
            # Calculate credit hours by enrollment type over time
            enrollment_ch = df.groupby(['Academic Year', 'Enrollment Type'])['Credit Hours'].sum().reset_index()
            
            col1, col2 = st.columns(2)
            
            with col1:
                st.markdown("#### Total Credit Hours by Enrollment Type Over Time")
                fig = go.Figure()
                
                color_map = {'Full-Time': '#2ca02c', 'Part-Time': '#FF8C00'}
                
                for enroll_type in ['Full-Time', 'Part-Time']:
                    data = enrollment_ch[enrollment_ch['Enrollment Type'] == enroll_type]
                    if len(data) > 0:
                        fig.add_trace(go.Scatter(
                            x=data['Academic Year'],
                            y=data['Credit Hours'],
                            mode='lines+markers',
                            name=enroll_type,
                            line=dict(color=color_map[enroll_type], width=3),
                            marker=dict(size=10)
                        ))
                
                fig.update_layout(
                    height=400,
                    xaxis_title="Academic Year",
                    yaxis_title="Total Credit Hours",
                    title="Credit Hours by Enrollment Type Over Time",
                    hovermode='x unified'
                )
                st.plotly_chart(fig, use_container_width=True)
            
            with col2:
                st.markdown("#### Credit Hours Comparison by Enrollment Type")
                fig = go.Figure()
                
                for enroll_type in ['Full-Time', 'Part-Time']:
                    data = enrollment_ch[enrollment_ch['Enrollment Type'] == enroll_type]
                    if len(data) > 0:
                        fig.add_trace(go.Bar(
                            x=data['Academic Year'],
                            y=data['Credit Hours'],
                            name=enroll_type,
                            marker_color=color_map[enroll_type],
                            text=data['Credit Hours'],
                            texttemplate='%{text:,.0f}',
                            textposition='auto'
                        ))
                
                fig.update_layout(
                    barmode='group',
                    height=400,
                    xaxis_title="Academic Year",
                    yaxis_title="Total Credit Hours",
                    title="Credit Hours by Enrollment Type (Grouped View)"
                )
                st.plotly_chart(fig, use_container_width=True)
            
            
            # Summary table
            st.markdown("#### Detailed Breakdown by Enrollment Type")
            enrollment_summary = enrollment_ch.pivot_table(
                index='Academic Year',
                columns='Enrollment Type',
                values='Credit Hours',
                fill_value=0
            ).reset_index()
            enrollment_summary['Total'] = enrollment_summary['Full-Time'] + enrollment_summary['Part-Time']
            enrollment_summary['FT %'] = (enrollment_summary['Full-Time'] / enrollment_summary['Total'] * 100).round(1)
            enrollment_summary['PT %'] = (enrollment_summary['Part-Time'] / enrollment_summary['Total'] * 100).round(1)
            st.dataframe(enrollment_summary, use_container_width=True)
            
            st.markdown("---")
            
            # Gender and Credit Hours
            st.markdown("### Credit Hours by Gender")
            
            gender_ch = df.groupby(['Academic Year', 'Gender'])['Credit Hours'].sum().reset_index()
            
            fig = go.Figure()
            for gender in df['Gender'].unique():
                gender_data = gender_ch[gender_ch['Gender'] == gender]
                fig.add_trace(go.Bar(
                    x=gender_data['Academic Year'],
                    y=gender_data['Credit Hours'],
                    name=gender,
                    text=gender_data['Credit Hours'],
                    texttemplate='%{text:,.0f}',
                    textposition='auto'
                ))
            
            fig.update_layout(
                barmode='group',
                height=400,
                xaxis_title="Academic Year",
                yaxis_title="Total Credit Hours",
                title="Credit Hours by Gender",
                colorway=['#2ca02c', '#155724']
            )
            st.plotly_chart(fig, use_container_width=True)
            
            # Average credit hours per student by gender
            col1, col2 = st.columns(2)
            
            with col1:
                st.markdown("#### Average Credit Hours per Student by Gender")
                avg_ch_gender = df.groupby('Gender')['Credit Hours'].mean().round(1)
                avg_ch_gender_df = avg_ch_gender.reset_index()
                avg_ch_gender_df.columns = ['Gender', 'Avg Credit Hours']
                
                fig = px.bar(
                    avg_ch_gender_df,
                    x='Gender',
                    y='Avg Credit Hours',
                    title="Average Credit Hours per Student",
                    text='Avg Credit Hours',
                    color='Gender',
                    color_discrete_map={'M': '#2ca02c', 'F': '#155724'}
                )
                fig.update_traces(texttemplate='%{text:.1f}', textposition='outside')
                fig.update_layout(height=350, showlegend=False)
                st.plotly_chart(fig, use_container_width=True)
            
            with col2:
                st.markdown("#### Credit Hours Distribution")
                st.dataframe(avg_ch_gender_df, use_container_width=True, hide_index=True)
                
                # Add total credit hours by gender for latest year
                latest_gender_ch = gender_ch[gender_ch['Academic Year'] == latest_year['Academic Year']]
                st.markdown(f"**Latest Year ({latest_year['Academic Year']}):**")
                for _, row in latest_gender_ch.iterrows():
                    st.metric(f"{row['Gender']} - Total CH", f"{row['Credit Hours']:,.0f}")
            
            st.markdown("---")
            
            # Age Group and Credit Hours
            st.markdown("### Credit Hours by Age Group")
            
            age_ch = df.groupby(['Academic Year', 'Age Group'])['Credit Hours'].sum().reset_index()
            
            fig = go.Figure()
            colors = {'Traditional': '#2ca02c', 'Non-Traditional': '#155724'}
            
            for age_group in df['Age Group'].unique():
                age_data = age_ch[age_ch['Age Group'] == age_group]
                fig.add_trace(go.Bar(
                    x=age_data['Academic Year'],
                    y=age_data['Credit Hours'],
                    name=age_group,
                    marker_color=colors.get(age_group, '#999999'),
                    text=age_data['Credit Hours'],
                    texttemplate='%{text:,.0f}',
                    textposition='auto'
                ))
            
            fig.update_layout(
                barmode='group',
                height=400,
                xaxis_title="Academic Year",
                yaxis_title="Total Credit Hours",
                title="Credit Hours by Age Group (Traditional vs Non-Traditional)"
            )
            st.plotly_chart(fig, use_container_width=True)
            
            # Average credit hours by age group
            col1, col2 = st.columns(2)
            
            with col1:
                st.markdown("#### Average Credit Hours per Student by Age Group")
                avg_ch_age = df.groupby('Age Group')['Credit Hours'].mean().round(1)
                avg_ch_age_df = avg_ch_age.reset_index()
                avg_ch_age_df.columns = ['Age Group', 'Avg Credit Hours']
                
                fig = px.bar(
                    avg_ch_age_df,
                    x='Age Group',
                    y='Avg Credit Hours',
                    title="Average Credit Hours per Student",
                    text='Avg Credit Hours',
                    color='Age Group',
                    color_discrete_map={'Traditional': '#2ca02c', 'Non-Traditional': '#155724'}
                )
                fig.update_traces(texttemplate='%{text:.1f}', textposition='outside')
                fig.update_layout(height=350, showlegend=False)
                st.plotly_chart(fig, use_container_width=True)
            
            with col2:
                st.markdown("#### Age Group Statistics")
                st.dataframe(avg_ch_age_df, use_container_width=True, hide_index=True)
                
                # Add comparison
                if len(avg_ch_age_df) == 2:
                    trad_avg = avg_ch_age_df[avg_ch_age_df['Age Group'] == 'Traditional']['Avg Credit Hours'].values[0]
                    nontrad_avg = avg_ch_age_df[avg_ch_age_df['Age Group'] == 'Non-Traditional']['Avg Credit Hours'].values[0]
                    diff = trad_avg - nontrad_avg
                    
                    st.markdown("**Comparison:**")
                    if diff > 0:
                        st.success(f"Traditional students take {diff:.1f} more credit hours on average")
                    else:
                        st.info(f"Non-traditional students take {abs(diff):.1f} more credit hours on average")
            
            st.markdown("---")
            
            # Ethnicity and Credit Hours
            if 'Ethnic Descr' in df.columns:
                st.markdown("### Credit Hours by Ethnicity")
                
                # Exclude NS category from credit hours analysis
                ethnic_ch = df[df['Ethnic Descr'] != 'NS'].groupby(['Academic Year', 'Ethnic Descr'])['Credit Hours'].sum().reset_index()
                
                fig = px.line(
                    ethnic_ch,
                    x='Academic Year',
                    y='Credit Hours',
                    color='Ethnic Descr',
                    markers=True,
                    title="Credit Hours by Ethnicity Over Time"
                )
                fig.update_layout(height=450, xaxis_title="Academic Year", yaxis_title="Total Credit Hours")
                st.plotly_chart(fig, use_container_width=True)
                
                # Average credit hours by ethnicity
                st.markdown("#### Average Credit Hours per Student by Ethnicity")
                
                # Exclude NS category
                avg_ch_ethnic = df[df['Ethnic Descr'] != 'NS'].groupby('Ethnic Descr').agg({
                    'Credit Hours': 'mean',
                    'ID': 'nunique'
                }).round(1).reset_index()
                avg_ch_ethnic.columns = ['Ethnicity', 'Avg Credit Hours', 'Student Count']
                avg_ch_ethnic = avg_ch_ethnic.sort_values('Avg Credit Hours', ascending=False)
                
                col1, col2 = st.columns([2, 1])
                
                with col1:
                    fig = px.bar(
                        avg_ch_ethnic,
                        x='Ethnicity',
                        y='Avg Credit Hours',
                        title="Average Credit Hours per Student by Ethnicity",
                        text='Avg Credit Hours',
                        color='Avg Credit Hours',
                        color_continuous_scale='Greens'
                    )
                    fig.update_traces(texttemplate='%{text:.1f}', textposition='outside')
                    fig.update_layout(height=400, xaxis_tickangle=-45, showlegend=False)
                    st.plotly_chart(fig, use_container_width=True)
                
                with col2:
                    st.markdown("#### Statistics by Ethnicity")
                    st.dataframe(avg_ch_ethnic, use_container_width=True, hide_index=True)
                
                # Latest year breakdown
                st.markdown(f"#### Credit Hours by Ethnicity - Latest Year ({latest_year['Academic Year']})")
                
                latest_ethnic_ch = ethnic_ch[ethnic_ch['Academic Year'] == latest_year['Academic Year']].sort_values('Credit Hours', ascending=False)
                latest_ethnic_ch['Percentage'] = (latest_ethnic_ch['Credit Hours'] / latest_ethnic_ch['Credit Hours'].sum() * 100).round(1)
                
                fig = px.bar(
                    latest_ethnic_ch,
                    x='Ethnic Descr',
                    y='Credit Hours',
                    title=f"Credit Hours Distribution by Ethnicity ({latest_year['Academic Year']})",
                    text='Credit Hours',
                    color='Credit Hours',
                    color_continuous_scale='Greens'
                )
                fig.update_traces(texttemplate='%{text:,.0f}', textposition='outside')
                fig.update_layout(height=400, xaxis_tickangle=-45, showlegend=False)
                st.plotly_chart(fig, use_container_width=True)
                
                st.dataframe(
                    latest_ethnic_ch[['Ethnic Descr', 'Credit Hours', 'Percentage']],
                    use_container_width=True,
                    hide_index=True
                )
            
            # Summary insights
            st.markdown("---")
            st.markdown("### 📊 Key Insights: Credit Hours by Demographics")
            
            # Calculate some key metrics
            male_avg = df[df['Gender'] == 'M']['Credit Hours'].mean()
            female_avg = df[df['Gender'] == 'F']['Credit Hours'].mean()
            trad_avg = df[df['Age Group'] == 'Traditional']['Credit Hours'].mean()
            nontrad_avg = df[df['Age Group'] == 'Non-Traditional']['Credit Hours'].mean()
            
            col1, col2, col3 = st.columns(3)
            
            with col1:
                st.metric("Avg CH - Male", f"{male_avg:.1f}")
                st.metric("Avg CH - Female", f"{female_avg:.1f}")
            
            with col2:
                st.metric("Avg CH - Traditional", f"{trad_avg:.1f}")
                st.metric("Avg CH - Non-Traditional", f"{nontrad_avg:.1f}")
            
            with col3:
                st.metric("Overall Avg CH", f"{df['Credit Hours'].mean():.1f}")
                st.metric("Total CH (All Years)", f"{df['Credit Hours'].sum():,.0f}")
            
            st.success("""
            **Strategic Recommendations:**
            - Monitor credit hour patterns across demographic groups
            - Identify groups that may need additional support to increase credit load
            - Develop targeted interventions for part-time students
            - Ensure equitable access to full-time enrollment opportunities
            - Track completion rates and credit accumulation by demographics
            """)
    
    # PAGE 4: PROJECTIONS
    elif page == "🎯 Projections":
        st.header("Credit Hour Projections")
        
        st.subheader("Projection to 2029-30 Target (120,000 Credit Hours)")
        
        # Create projection data
        historical_years = list(yearly_summary['Academic Year'])
        historical_values = list(yearly_summary['Total Credit Hours'])
        
        proj_years = ['2025-26', '2026-27', '2027-28', '2028-29', '2029-30']
        proj_values = [projections[year] for year in proj_years]
        
        # Combined chart
        fig = go.Figure()
        
        fig.add_trace(go.Scatter(
            x=historical_years,
            y=historical_values,
            mode='lines+markers',
            name='Actual',
            line=dict(color='#2ca02c', width=3),
            marker=dict(size=10)
        ))
        
        fig.add_trace(go.Scatter(
            x=proj_years,
            y=proj_values,
            mode='lines+markers',
            name='Projected',
            line=dict(color='#155724', width=3, dash='dash'),
            marker=dict(size=10, symbol='square')
        ))
        
        fig.add_hline(
            y=120000,
            line_dash="dot",
            line_color="red",
            annotation_text="(120,000)",
            annotation_position="bottom right"
        )
        
        fig.update_layout(
            height=500,
            xaxis_title="Academic Year",
            yaxis_title="Credit Hours",
            hovermode='x unified'
        )
        st.plotly_chart(fig, use_container_width=True)
        
        # Methodology and projections
        col1, col2 = st.columns(2)
        
        with col1:
            st.subheader("Projection Methodology")
            st.markdown(f"""
            **Method:** Linear Regression
            
            **Model Statistics:**
            - R-squared: {projections['r_squared']:.4f}
            - Average Growth Rate: {projections['avg_growth_rate']:.2f}% per year
            - Annual Increment: ~{projections['slope']:,.0f} credit hours
            
            **Approach:**
            Linear regression model fitted to 5-year historical data to project future credit hour production based on observed trends.
            """)
        
        with col2:
            st.subheader("Projected Goals")
            
            st.metric("2027-28 Academic Year", f"{projections['2027-28']:,}", "credit hours")
            st.metric("2028-29 Academic Year", f"{projections['2028-29']:,}", "credit hours")
            st.metric("2029-30 Academic Year", f"{projections['2029-30']:,}", "TARGET")
        
        # Gap analysis
        st.markdown("---")
        st.subheader("Gap Analysis")
        
        current_ch = latest_year['Total Credit Hours']
        target = 120000
        gap = target - current_ch
        years_remaining = 5
        annual_increase = gap / years_remaining
        
        col1, col2, col3 = st.columns(3)
        
        with col1:
            st.metric("Current Credit Hours", f"{current_ch:,}")
        
        with col2:
            st.metric("Gap to Target", f"{gap:,}", "credit hours needed")
        
        with col3:
            st.metric("Annual Increase Needed", f"{annual_increase:,.0f}", "per year")
        
        if annual_increase > projections['slope']:
            st.warning(f"""
            ⚠️ **Acceleration Required!**
            
            Based on current trends ({projections['slope']:,.0f} credit hours/year), BSC needs to 
            **accelerate growth** by approximately {annual_increase - projections['slope']:,.0f} 
            credit hours per year to reach the 120,000 target by 2029-30.
            """)
        else:
            st.success("✅ Current trend is on track to meet the 2029-30 target!")
    
    # PAGE 5: STRATEGIC INSIGHTS
    elif page == "💡 Strategic Insights":
        st.header("Strategic Insights & Recommendations")
        
        st.subheader("📊 Executive Summary")
        
        headcount_change = latest_year['Student Headcount'] - first_year['Student Headcount']
        credit_change = latest_year['Total Credit Hours'] - first_year['Total Credit Hours']
        
        col1, col2, col3 = st.columns(3)
        
        with col1:
            st.metric(
                "5-Year Headcount Change",
                f"{headcount_change:+,}",
                f"{(headcount_change/first_year['Student Headcount']*100):+.1f}%"
            )
        
        with col2:
            st.metric(
                "5-Year Credit Hour Change",
                f"{credit_change:+,}",
                f"{(credit_change/first_year['Total Credit Hours']*100):+.1f}%"
            )
        
        with col3:
            st.metric(
                "Target Achievement Risk",
                "MODERATE" if projections['slope'] * 5 < 120000 - latest_year['Total Credit Hours'] else "LOW",
                "Requires strategic action"
            )
        
        st.markdown("---")
        
        # Key findings
        st.subheader("🔍 Key Findings")
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.markdown("""
            **Enrollment Trends:**
            - Student headcount shows {trend} trajectory
            - Credit hour production growing at ~{rate}% annually
            - Full-time enrollment at {ft}%
            - Part-time students represent growth opportunity
            
            **Demographics:**
            - Traditional students (<25): {trad}%
            - Non-traditional students growing market
            - Gender distribution: {male}% M / {fem}% F
            """.format(
                trend="positive" if headcount_change > 0 else "declining",
                rate=f"{projections['avg_growth_rate']:.1f}",
                ft=f"{latest_year['Full-Time %']:.1f}",
                trad=f"{latest_year['Traditional %']:.1f}",
                male=f"{latest_year['Male %']:.1f}",
                fem=f"{latest_year['Female %']:.1f}"
            ))
        
        with col2:
            st.markdown(f"""
            **Projection Analysis:**
            - 2027-28 projection: {projections['2027-28']:,} credit hours
            - 2028-29 projection: {projections['2028-29']:,} credit hours
            - 2029-30 target: 120,000 credit hours
            - Gap requires accelerated growth
            
            **Critical Success Factors:**
            - Increase enrollment by 3-5% annually
            - Boost full-time enrollment percentage
            - Expand online and evening programs
            - Improve retention rates
            """)
        
        st.markdown("---")
        
        # Strategic recommendations
        st.subheader("💡 Strategic Recommendations")
        
        tab1, tab2, tab3 = st.tabs(["Enrollment Growth", "Student Success", "Program Development"])
        
        with tab1:
            st.markdown("""
            ### Enrollment Growth Strategies
            
            **1. Expand Recruitment Efforts**
            - Target non-traditional students (age 25+) with flexible programs
            - Develop dual enrollment partnerships with local high schools
            - Create early college programs for high-achieving students
            - Implement data-driven recruitment campaigns
            
            **2. Increase Market Penetration**
            - Expand online and hybrid course offerings
            - Develop evening and weekend programs for working adults
            - Create accelerated degree pathways (year-round enrollment)
            - Build corporate partnerships for workforce development
            
            **3. Geographic Expansion**
            - Consider satellite campuses or learning centers
            - Develop robust online degree programs
            - Partner with community colleges for transfer pathways
            """)
        
        with tab2:
            st.markdown("""
            ### Student Success & Retention
            
            **1. Retention Programs**
            - Implement early alert system for at-risk students
            - Enhance academic advising and mentoring
            - Develop first-year experience programs
            - Create peer tutoring and support networks
            
            **2. Increase Credit Load**
            - Encourage part-time students to enroll in more credits
            - Offer financial incentives for full-time enrollment
            - Improve course availability and scheduling
            - Reduce time-to-degree through better planning
            
            **3. Student Support Services**
            - Expand mental health and wellness resources
            - Enhance career services and job placement
            - Provide emergency financial assistance
            - Improve technology and infrastructure
            """)
        
        with tab3:
            st.markdown("""
            ### Program Development
            
            **1. High-Demand Programs**
            - Launch programs in healthcare, technology, and business
            - Develop stackable credentials and certificates
            - Create competency-based education options
            - Build professional and continuing education offerings
            
            **2. Academic Calendar Optimization**
            - Expand summer and winter term offerings
            - Create intensive short-term courses
            - Develop year-round enrollment options
            - Implement flexible start dates
            
            **3. Partnership Development**
            - Build corporate training partnerships
            - Create apprenticeship and internship programs
            - Develop articulation agreements with 2-year colleges
            - Partner with K-12 for dual enrollment
            """)
        
        st.markdown("---")
        
        # Implementation roadmap
        st.subheader("🗓️ Implementation Roadmap")
        
        roadmap = pd.DataFrame({
            'Timeline': ['Short-Term (0-12 months)', 'Medium-Term (1-2 years)', 'Long-Term (3-5 years)'],
            'Key Actions': [
                'Launch recruitment campaigns, implement retention system, expand online courses',
                'Develop new programs, build partnerships, enhance student services',
                'Open satellite locations, establish corporate partnerships, achieve 120K target'
            ],
            'Expected Impact': [
                '+2-3% enrollment growth',
                '+4-6% credit hour growth',
                'Achieve 120,000 credit hour target'
            ]
        })
        
        st.table(roadmap)
        
        st.success("""
        **Success requires a coordinated, multi-year strategy focusing on:**
        1. Growing new student enrollment
        2. Improving retention and persistence
        3. Increasing average credit load per student
        4. Expanding program offerings and delivery methods
        """)

# Run the app
if __name__ == "__main__":
    main()