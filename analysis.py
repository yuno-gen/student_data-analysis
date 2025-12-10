"""
BSC Enrollment Analysis - Python Implementation
Step 1: Data Processing and Trend Analysis
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.linear_model import LinearRegression
import warnings
warnings.filterwarnings('ignore')

# Set style for better visualizations
sns.set_style("whitegrid")
plt.rcParams['figure.figsize'] = (12, 6)

class EnrollmentAnalyzer:
    """
    Main class for analyzing BSC enrollment data
    """
    
    def __init__(self, filepath):
        """Initialize with data file path"""
        self.filepath = filepath
        self.df = None
        self.yearly_summary = None
        self.projections = None
        
    def load_data(self):
        """Load Excel data"""
        print("Loading data...")
        self.df = pd.read_excel(self.filepath)
        print(f"Data loaded: {len(self.df)} rows")
        print(f"Columns: {list(self.df.columns)}")
        return self.df
    
    def clean_data(self):
        """Clean and prepare data for analysis"""
        print("\nCleaning data...")
        
        # Check for missing values
        print(f"Missing values:\n{self.df.isnull().sum()}")
        
        # Remove any rows with missing critical data (use 'ID' instead of 'Student ID')
        self.df = self.df.dropna(subset=['ID', 'Academic Year', 'Credit Hours'])
        
        # Ensure numeric columns are correct type
        self.df['Credit Hours'] = pd.to_numeric(self.df['Credit Hours'], errors='coerce')
        self.df['Age'] = pd.to_numeric(self.df['Age'], errors='coerce')
        
        print(f"Clean data: {len(self.df)} rows")
        return self.df
    
    def create_derived_columns(self):
        """Create calculated columns for analysis"""
        print("\nCreating derived columns...")
        
        # Full-time vs Part-time
        self.df['Enrollment Type'] = self.df['Credit Hours'].apply(
            lambda x: 'Full-Time' if x >= 12 else 'Part-Time'
        )
        
        # Traditional vs Non-Traditional
        self.df['Age Group'] = self.df['Age'].apply(
            lambda x: 'Traditional' if x < 25 else 'Non-Traditional'
        )
        
        print("Derived columns created: Enrollment Type, Age Group")
        return self.df
    
    def analyze_by_year(self):
        """
        Perform comprehensive analysis by academic year
        Returns yearly summary dataframe
        """
        print("\n" + "="*60)
        print("YEARLY ANALYSIS")
        print("="*60)
        
        yearly_data = []
        
        for year in sorted(self.df['Academic Year'].unique()):
            year_df = self.df[self.df['Academic Year'] == year]
            
            # Basic metrics (use 'ID' instead of 'Student ID')
            headcount = year_df['ID'].nunique()
            total_credit_hours = year_df['Credit Hours'].sum()
            
            # Enrollment type counts
            ft_count = len(year_df[year_df['Enrollment Type'] == 'Full-Time'])
            pt_count = len(year_df[year_df['Enrollment Type'] == 'Part-Time'])
            total_enrollments = ft_count + pt_count
            
            ft_percent = (ft_count / total_enrollments * 100) if total_enrollments > 0 else 0
            pt_percent = (pt_count / total_enrollments * 100) if total_enrollments > 0 else 0
            
            # Age group counts
            trad_count = len(year_df[year_df['Age Group'] == 'Traditional'])
            nontrad_count = len(year_df[year_df['Age Group'] == 'Non-Traditional'])
            age_total = trad_count + nontrad_count
            
            trad_percent = (trad_count / age_total * 100) if age_total > 0 else 0
            nontrad_percent = (nontrad_count / age_total * 100) if age_total > 0 else 0
            
            # Gender counts
            male_count = len(year_df[year_df['Gender'] == 'M'])
            female_count = len(year_df[year_df['Gender'] == 'F'])
            gender_total = male_count + female_count
            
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
        
        self.yearly_summary = pd.DataFrame(yearly_data)
        print("\n" + self.yearly_summary.to_string(index=False))
        
        return self.yearly_summary
    
    def calculate_projections(self, target_year='2029-30', target_value=120000):
        """
        Calculate credit hour projections using linear regression
        """
        print("\n" + "="*60)
        print("CREDIT HOUR PROJECTIONS")
        print("="*60)
        
        # Prepare data for regression
        years = self.yearly_summary['Academic Year'].values
        credit_hours = self.yearly_summary['Total Credit Hours'].values
        
        # Convert years to numeric (0, 1, 2, 3, 4)
        X = np.arange(len(years)).reshape(-1, 1)
        y = credit_hours
        
        # Fit linear regression model
        model = LinearRegression()
        model.fit(X, y)
        
        # Calculate metrics
        slope = model.coef_[0]
        intercept = model.intercept_
        r_squared = model.score(X, y)
        
        # Calculate average growth rate
        growth_rates = []
        for i in range(1, len(credit_hours)):
            rate = ((credit_hours[i] - credit_hours[i-1]) / credit_hours[i-1]) * 100
            growth_rates.append(rate)
        avg_growth_rate = np.mean(growth_rates)
        
        print(f"\nLinear Regression Model:")
        print(f"  Slope (annual increment): {slope:,.0f} credit hours/year")
        print(f"  Intercept: {intercept:,.0f}")
        print(f"  R-squared: {r_squared:.4f}")
        print(f"  Average Growth Rate: {avg_growth_rate:.2f}% per year")
        
        # Project future years
        last_year_index = len(years) - 1
        current_year = years[-1]
        
        projections = {
            'Method': 'Linear Regression',
            'Slope': slope,
            'Avg Growth Rate': avg_growth_rate,
            'R-squared': r_squared
        }
        
        # Calculate projections
        projection_years = ['2025-26', '2026-27', '2027-28', '2028-29', target_year]
        
        print(f"\nProjected Credit Hours:")
        for i, proj_year in enumerate(projection_years, start=1):
            projected_value = model.predict([[last_year_index + i]])[0]
            projections[proj_year] = int(projected_value)
            
            if proj_year == target_year:
                # Override with target
                projections[proj_year] = target_value
                gap = target_value - int(projected_value)
                print(f"  {proj_year}: {target_value:,} (TARGET)")
                print(f"    Gap from trend: {gap:,} credit hours")
                print(f"    Additional annual growth needed: {gap/(i):.0f} credit hours/year")
            else:
                print(f"  {proj_year}: {int(projected_value):,}")
        
        self.projections = projections
        return projections
    
    def visualize_trends(self, save_plots=True):
        """
        Create comprehensive visualizations
        """
        print("\n" + "="*60)
        print("GENERATING VISUALIZATIONS")
        print("="*60)
        
        # 1. Student Headcount Trend
        plt.figure(figsize=(12, 6))
        plt.plot(self.yearly_summary['Academic Year'], 
                self.yearly_summary['Student Headcount'], 
                marker='o', linewidth=2, markersize=8, color='#3b82f6')
        plt.title('Student Headcount Trend (5 Years)', fontsize=16, fontweight='bold')
        plt.xlabel('Academic Year', fontsize=12)
        plt.ylabel('Number of Students', fontsize=12)
        plt.grid(True, alpha=0.3)
        plt.xticks(rotation=45)
        for i, v in enumerate(self.yearly_summary['Student Headcount']):
            plt.text(i, v + 50, f'{v:,}', ha='center', fontsize=10)
        plt.tight_layout()
        if save_plots:
            plt.savefig('1_headcount_trend.png', dpi=300, bbox_inches='tight')
        plt.show()
        
        # 2. Credit Hours Trend with Projections
        plt.figure(figsize=(14, 7))
        
        # Historical data
        years = list(self.yearly_summary['Academic Year'])
        credit_hours = list(self.yearly_summary['Total Credit Hours'])
        
        # Add projections
        proj_years = ['2025-26', '2026-27', '2027-28', '2028-29', '2029-30']
        proj_values = [self.projections[y] for y in proj_years]
        
        all_years = years + proj_years
        all_values = credit_hours + [None]*5
        proj_line = [None]*len(years) + proj_values
        
        plt.plot(years, credit_hours, marker='o', linewidth=2.5, markersize=10, 
                color='#10b981', label='Actual', zorder=3)
        plt.plot(proj_years, proj_values, marker='s', linewidth=2.5, markersize=10, 
                color='#f59e0b', linestyle='--', label='Projected', zorder=3)
        
        # Highlight target
        plt.axhline(y=120000, color='red', linestyle=':', linewidth=2, 
                   label='2029-30 Target (120,000)', zorder=2)
        
        plt.title('Credit Hours Trend & Projections', fontsize=16, fontweight='bold')
        plt.xlabel('Academic Year', fontsize=12)
        plt.ylabel('Total Credit Hours', fontsize=12)
        plt.legend(fontsize=11)
        plt.grid(True, alpha=0.3)
        plt.xticks(rotation=45)
        plt.tight_layout()
        if save_plots:
            plt.savefig('2_credit_hours_projection.png', dpi=300, bbox_inches='tight')
        plt.show()
        
        # 3. Full-Time vs Part-Time Distribution
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6))
        
        # Stacked bar chart
        x = np.arange(len(self.yearly_summary))
        width = 0.6
        
        ax1.bar(x, self.yearly_summary['Full-Time Count'], width, 
               label='Full-Time', color='#3b82f6')
        ax1.bar(x, self.yearly_summary['Part-Time Count'], width, 
               bottom=self.yearly_summary['Full-Time Count'],
               label='Part-Time', color='#8b5cf6')
        
        ax1.set_xlabel('Academic Year', fontsize=12)
        ax1.set_ylabel('Number of Enrollments', fontsize=12)
        ax1.set_title('Full-Time vs Part-Time Enrollment', fontsize=14, fontweight='bold')
        ax1.set_xticks(x)
        ax1.set_xticklabels(self.yearly_summary['Academic Year'], rotation=45)
        ax1.legend()
        ax1.grid(True, alpha=0.3, axis='y')
        
        # Percentage line chart
        ax2.plot(self.yearly_summary['Academic Year'], 
                self.yearly_summary['Full-Time %'], 
                marker='o', linewidth=2, markersize=8, label='Full-Time %', color='#3b82f6')
        ax2.plot(self.yearly_summary['Academic Year'], 
                self.yearly_summary['Part-Time %'], 
                marker='s', linewidth=2, markersize=8, label='Part-Time %', color='#8b5cf6')
        
        ax2.set_xlabel('Academic Year', fontsize=12)
        ax2.set_ylabel('Percentage (%)', fontsize=12)
        ax2.set_title('Enrollment Type Distribution (%)', fontsize=14, fontweight='bold')
        ax2.legend()
        ax2.grid(True, alpha=0.3)
        ax2.set_ylim([0, 100])
        plt.setp(ax2.xaxis.get_majorticklabels(), rotation=45)
        
        plt.tight_layout()
        if save_plots:
            plt.savefig('3_enrollment_type.png', dpi=300, bbox_inches='tight')
        plt.show()
        
        # 4. Age Demographics
        fig, ax = plt.subplots(figsize=(12, 6))
        
        x = np.arange(len(self.yearly_summary))
        width = 0.35
        
        ax.bar(x - width/2, self.yearly_summary['Traditional Count'], width, 
              label='Traditional (<25)', color='#10b981')
        ax.bar(x + width/2, self.yearly_summary['Non-Traditional Count'], width, 
              label='Non-Traditional (≥25)', color='#f59e0b')
        
        ax.set_xlabel('Academic Year', fontsize=12)
        ax.set_ylabel('Number of Students', fontsize=12)
        ax.set_title('Traditional vs Non-Traditional Age Distribution', fontsize=14, fontweight='bold')
        ax.set_xticks(x)
        ax.set_xticklabels(self.yearly_summary['Academic Year'], rotation=45)
        ax.legend()
        ax.grid(True, alpha=0.3, axis='y')
        
        plt.tight_layout()
        if save_plots:
            plt.savefig('4_age_distribution.png', dpi=300, bbox_inches='tight')
        plt.show()
        
        # 5. Gender Distribution
        fig, ax = plt.subplots(figsize=(12, 6))
        
        x = np.arange(len(self.yearly_summary))
        width = 0.35
        
        ax.bar(x - width/2, self.yearly_summary['Male Count'], width, 
              label='Male', color='#3b82f6')
        ax.bar(x + width/2, self.yearly_summary['Female Count'], width, 
              label='Female', color='#ec4899')
        
        ax.set_xlabel('Academic Year', fontsize=12)
        ax.set_ylabel('Number of Students', fontsize=12)
        ax.set_title('Gender Distribution by Year', fontsize=14, fontweight='bold')
        ax.set_xticks(x)
        ax.set_xticklabels(self.yearly_summary['Academic Year'], rotation=45)
        ax.legend()
        ax.grid(True, alpha=0.3, axis='y')
        
        plt.tight_layout()
        if save_plots:
            plt.savefig('5_gender_distribution.png', dpi=300, bbox_inches='tight')
        plt.show()
        
        # 6. Term Distribution (if Term column exists)
        if 'Term' in self.df.columns:
            print("\nGenerating term distribution visualization...")
            
            # Create term summary
            term_summary = self.df.groupby(['Academic Year', 'Term']).agg({
                'ID': 'nunique',
                'Credit Hours': 'sum'
            }).reset_index()
            term_summary.columns = ['Academic Year', 'Term', 'Student Count', 'Credit Hours']
            
            fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6))
            
            # Pivot for plotting
            pivot_students = term_summary.pivot(
                index='Academic Year',
                columns='Term',
                values='Student Count'
            ).fillna(0)
            
            pivot_credits = term_summary.pivot(
                index='Academic Year',
                columns='Term',
                values='Credit Hours'
            ).fillna(0)
            
            # Students per term
            pivot_students.plot(kind='bar', ax=ax1, width=0.8)
            ax1.set_xlabel('Academic Year', fontsize=12)
            ax1.set_ylabel('Number of Students', fontsize=12)
            ax1.set_title('Student Enrollment by Term', fontsize=14, fontweight='bold')
            ax1.legend(title='Term', fontsize=10)
            ax1.grid(True, alpha=0.3, axis='y')
            plt.setp(ax1.xaxis.get_majorticklabels(), rotation=45)
            
            # Credit hours per term
            pivot_credits.plot(kind='bar', ax=ax2, width=0.8)
            ax2.set_xlabel('Academic Year', fontsize=12)
            ax2.set_ylabel('Total Credit Hours', fontsize=12)
            ax2.set_title('Credit Hours by Term', fontsize=14, fontweight='bold')
            ax2.legend(title='Term', fontsize=10)
            ax2.grid(True, alpha=0.3, axis='y')
            plt.setp(ax2.xaxis.get_majorticklabels(), rotation=45)
            
            plt.tight_layout()
            if save_plots:
                plt.savefig('6_term_distribution.png', dpi=300, bbox_inches='tight')
            plt.show()
            
            # Term summary table
            print("\n" + "="*60)
            print("TERM DISTRIBUTION SUMMARY")
            print("="*60)
            print("\nStudents per Term:")
            print(pivot_students.to_string())
            print("\nCredit Hours per Term:")
            print(pivot_credits.to_string())
        
        print("\nAll visualizations saved!")
    
    def export_for_powerbi(self, output_file='bsc_enrollment_powerbi.xlsx'):
        """
        Export cleaned data and summary tables for Power BI
        """
        print("\n" + "="*60)
        print("EXPORTING DATA FOR POWER BI")
        print("="*60)
        
        with pd.ExcelWriter(output_file, engine='openpyxl') as writer:
            # Export raw cleaned data
            self.df.to_excel(writer, sheet_name='Raw Data', index=False)
            
            # Export yearly summary
            self.yearly_summary.to_excel(writer, sheet_name='Yearly Summary', index=False)
            
            # Export projections
            proj_df = pd.DataFrame([
                {'Academic Year': '2025-26', 'Projected Credit Hours': self.projections['2025-26'], 'Type': 'Projection'},
                {'Academic Year': '2026-27', 'Projected Credit Hours': self.projections['2026-27'], 'Type': 'Projection'},
                {'Academic Year': '2027-28', 'Projected Credit Hours': self.projections['2027-28'], 'Type': 'Projection'},
                {'Academic Year': '2028-29', 'Projected Credit Hours': self.projections['2028-29'], 'Type': 'Projection'},
                {'Academic Year': '2029-30', 'Projected Credit Hours': self.projections['2029-30'], 'Type': 'Target'}
            ])
            proj_df.to_excel(writer, sheet_name='Projections', index=False)
            
            # Create a combined table for easier Power BI visualization
            combined = self.yearly_summary[['Academic Year', 'Total Credit Hours']].copy()
            combined['Type'] = 'Actual'
            combined.columns = ['Academic Year', 'Credit Hours', 'Type']
            
            proj_df_simple = proj_df[['Academic Year', 'Projected Credit Hours', 'Type']].copy()
            proj_df_simple.columns = ['Academic Year', 'Credit Hours', 'Type']
            
            combined_all = pd.concat([combined, proj_df_simple], ignore_index=True)
            combined_all.to_excel(writer, sheet_name='Combined Credit Hours', index=False)
        
        print(f"\nData exported to: {output_file}")
        print("Sheets created:")
        print("  - Raw Data: Full cleaned dataset")
        print("  - Yearly Summary: Aggregated metrics by year")
        print("  - Projections: Future credit hour projections")
        print("  - Combined Credit Hours: Actual + Projected data")
    
    def generate_report(self):
        """
        Generate comprehensive text report
        """
        print("\n" + "="*60)
        print("EXECUTIVE SUMMARY REPORT")
        print("="*60)
        
        first_year = self.yearly_summary.iloc[0]
        last_year = self.yearly_summary.iloc[-1]
        
        headcount_change = last_year['Student Headcount'] - first_year['Student Headcount']
        headcount_pct = (headcount_change / first_year['Student Headcount']) * 100
        
        credit_change = last_year['Total Credit Hours'] - first_year['Total Credit Hours']
        credit_pct = (credit_change / first_year['Total Credit Hours']) * 100
        
        print(f"\n1. ENROLLMENT OVERVIEW")
        print(f"   Period: {first_year['Academic Year']} to {last_year['Academic Year']}")
        print(f"   Student Headcount Change: {headcount_change:+,} ({headcount_pct:+.1f}%)")
        print(f"   Credit Hours Change: {credit_change:+,} ({credit_pct:+.1f}%)")
        
        print(f"\n2. CURRENT STATUS ({last_year['Academic Year']})")
        print(f"   Total Students: {last_year['Student Headcount']:,}")
        print(f"   Total Credit Hours: {last_year['Total Credit Hours']:,}")
        print(f"   Full-Time: {last_year['Full-Time %']:.1f}%")
        print(f"   Part-Time: {last_year['Part-Time %']:.1f}%")
        print(f"   Traditional Age: {last_year['Traditional %']:.1f}%")
        print(f"   Non-Traditional Age: {last_year['Non-Traditional %']:.1f}%")
        
        print(f"\n3. PROJECTIONS TO 2029-30 TARGET")
        print(f"   2027-28 Goal: {self.projections['2027-28']:,} credit hours")
        print(f"   2028-29 Goal: {self.projections['2028-29']:,} credit hours")
        print(f"   2029-30 Target: {self.projections['2029-30']:,} credit hours")
        print(f"   Average Annual Growth Needed: {self.projections['Slope']:,.0f} credit hours/year")
        
        gap = 120000 - last_year['Total Credit Hours']
        years_remaining = 5
        annual_increase_needed = gap / years_remaining
        
        print(f"\n4. GAP ANALYSIS")
        print(f"   Current Credit Hours: {last_year['Total Credit Hours']:,}")
        print(f"   Target (2029-30): 120,000")
        print(f"   Gap: {gap:,} credit hours")
        print(f"   Annual Increase Needed: {annual_increase_needed:,.0f} credit hours/year")
        print(f"   Historical Trend: {self.projections['Slope']:,.0f} credit hours/year")
        
        if annual_increase_needed > self.projections['Slope']:
            print(f"   ⚠ WARNING: Need to accelerate growth beyond current trend!")
        
        print("\n" + "="*60)

# Main execution function
def main():
    """
    Main execution function
    """
    print("BSC ENROLLMENT ANALYSIS")
    print("="*60)
    
    # Initialize analyzer
    analyzer = EnrollmentAnalyzer('./data/Inst._Data_Analyst_pre-interview_activity_2025_Dec.xlsx')
    
    # Load and process data
    analyzer.load_data()
    analyzer.clean_data()
    analyzer.create_derived_columns()
    
    # Perform analysis
    analyzer.analyze_by_year()
    analyzer.calculate_projections()
    
    # Generate visualizations
    analyzer.visualize_trends(save_plots=True)
    
    # Export for Power BI
    analyzer.export_for_powerbi()
    
    # Generate report
    analyzer.generate_report()
    
    print("\n" + "="*60)
    print("ANALYSIS COMPLETE!")
    print("="*60)
    print("\nNext Steps:")
    print("1. Review generated PNG files for visualizations")
    print("2. Check 'bsc_enrollment_powerbi.xlsx' for Power BI import")
    print("3. Use this data for Streamlit dashboard development")
    
    return analyzer

if __name__ == "__main__":
    analyzer = main()