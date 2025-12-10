# Trend Analysis Implementation Plan

## Overview
Add comprehensive trend visualization and analysis for all key metrics across the dashboard.

## Current State Analysis

### ✅ Already Has Trend Visualization:
1. **Total Student Headcount** - Line chart (Overview page)
2. **Full-Time vs Part-Time Percentages** - Line chart (Enrollment Trends page)

### ❌ Needs Trend Visualization:
1. **Total Credit Hours** - Currently bar chart, needs line chart
2. **Full-Time vs Part-Time Counts** - Currently stacked bar, needs line chart
3. **Traditional vs Non-Traditional** - Currently grouped bar, needs line chart
4. **Gender Distribution** - Currently grouped bar, needs line chart

## Implementation Plan

### 1. Overview Page Updates

#### a. Total Student Headcount by Academic Year
- **Status**: ✅ Already has line chart
- **Enhancement**: Add growth rate annotation, trend direction indicator
- **Location**: Lines 349-359

#### b. Total Credit Hours by Academic Year  
- **Status**: ❌ Currently bar chart
- **Action**: 
  - Convert bar chart to line chart (or add line chart alongside)
  - Add trend line showing growth direction
  - Add growth rate annotation
- **Location**: Lines 361-371

### 2. Enrollment Trends Page Updates

#### c. Full-Time vs. Part-Time Students by Academic Year
- **Status**: ⚠️ Has stacked bar and percentage line
- **Action**:
  - Add line chart showing count trends (Full-Time and Part-Time as separate lines)
  - Keep existing stacked bar for composition view
  - Add trend statistics (growth rates for each type)
- **Location**: Lines 479-527

### 3. Demographics Page Updates

#### d. Traditional vs. Non-Traditional Age Students by Academic Year
- **Status**: ❌ Currently grouped bar chart only
- **Action**:
  - Add line chart showing trend over time (two lines: Traditional and Non-Traditional)
  - Keep grouped bar chart for comparison view
  - Add percentage trend line chart
  - Add growth rate metrics
- **Location**: Lines 671-710

#### e. Gender Distribution by Academic Year
- **Status**: ❌ Currently grouped bar chart only
- **Action**:
  - Add line chart showing trend over time (two lines: Male and Female)
  - Keep grouped bar chart for comparison view
  - Add percentage trend line chart
  - Add growth rate metrics
- **Location**: Lines 712-750

## Detailed Implementation Strategy

### Chart Types to Add:

1. **Line Charts for Trends** (Primary visualization)
   - Show continuous trend over 5 years
   - Use green (#2ca02c) and dark green (#155724) for two-series charts
   - Add markers for data points
   - Include hover information

2. **Dual Visualization Approach**
   - Keep existing bar charts for composition/comparison
   - Add line charts for trend analysis
   - Use tabs or side-by-side layout

3. **Trend Statistics to Add**
   - Growth rate (percentage change)
   - Trend direction (↑ increasing, ↓ decreasing, → stable)
   - Year-over-year change indicators
   - 5-year total change

4. **Visual Enhancements**
   - Add trend arrows/indicators
   - Highlight significant changes
   - Add annotations for key milestones

## File Structure Changes

### Functions to Create:
1. `calculate_trend_metrics()` - Calculate growth rates and trend directions
2. `create_trend_line_chart()` - Standardized function for creating trend line charts

### Sections to Modify:
1. **Overview Page** (Lines ~240-473)
   - Update Credit Hours chart
   - Enhance Headcount chart

2. **Enrollment Trends Page** (Lines ~475-527)
   - Add Full-Time/Part-Time count trend line chart

3. **Demographics Page** (Lines ~665-750)
   - Add Traditional/Non-Traditional trend line chart
   - Add Gender trend line chart

## Execution Order

1. **Phase 1**: Create helper functions for trend calculations
2. **Phase 2**: Update Overview page (Credit Hours trend)
3. **Phase 3**: Update Enrollment Trends page (Full-Time/Part-Time trends)
4. **Phase 4**: Update Demographics page (Age and Gender trends)
5. **Phase 5**: Add trend statistics and annotations across all charts

## Color Scheme (Maintain Consistency)
- Single line: Green (#2ca02c)
- Two lines: Green (#2ca02c) and Dark Green (#155724)
- Trend indicators: Green for positive, Dark Green for negative/alternative

## Expected Outcome

After implementation, all 5 metrics will have:
- ✅ Clear trend visualization (line charts)
- ✅ Growth rate statistics
- ✅ Year-over-year comparison
- ✅ Visual trend indicators
- ✅ Consistent styling across dashboard

