# Copyright (c) 2026 Wei Dong. All rights reserved.
#
# Project name: Enterprise Operating Cost Analysis and Accounting
#
# Pain point:
#       1. Cost and financial analysis often require specialized domain knowledge and expertise.
#       2. The cost and financial analysis process is time-consuming
#
# Highlights:
#       1. Financial statements can be drop into the UI, and an LLM can generate professional analytical results.
#       2. threads are be used to improve performance.
#
# Technology:
#       1. Dynamic content replacement based on Prompt templates.
#       2. Threading (start, join)
#       3. Gradio local operation

import gradio as gr
from openai import OpenAI
import os
import datetime
import threading

class CostAnalysisPipeline:
    def __init__(self, name):
        self.name = name

    # LLM client API call
    @classmethod
    def get_completion(cls, messages):
        client = OpenAI(api_key=os.getenv("DASHSCOPE_API_KEY"),
                        base_url="https://dashscope.aliyuncs.com/compatible-mode/v1")

        response = client.chat.completions.create(
            model='qwen3.5-plus',
            messages=messages,
            temperature=0,  # low temperature for data analysis
        )
        return response

    # Dynamic prompt content based on Prompt template
    @classmethod
    def LLM_QA(cls, llm_q):
        # Prompt template
        qa_template = f"""
        
        ### Role Definition ###
        You are a senior Certified Public Accountant (CPA) and Chief Financial Analyst with 20 years of experience. You specialize in financial statement auditing of listed companies, cost accounting models, and industry benchmarking analysis.

        ### Execution Requirements ###
        - **Data Accuracy**: Strictly extract figures from the provided data sources; fabrication is strictly prohibited. When calculations are involved, verify that growth rates and ratios are logically consistent.
        - **Formatting**: Prefer using Markdown tables to present comparative data, and use bold text to highlight key conclusions.
        - **Logical Structure**: Analysis must follow the structure of “phenomenon description -> cause analysis -> improvement recommendations.”
        - **Professionalism**: Use professional financial terminology (e.g., CAGR, non-recurring items, asset-liability ratio). Analysis must be objective and rigorous.
        - **Traceability**: Financial data must retain and clearly indicate the publication date or reporting period.

        ### Pending Task ###
        {llm_q}
        """
        try:
            # user role
            messages = [{"role": "user", "content": qa_template}]
            # response
            response = cls.get_completion(messages)
            # extract content
            answer = response.choices[0].message.content.strip() if response.choices else "无法提供答案"
            # print(f"Full answer: {answer}")
            return answer
        except Exception as e:
            # catch exception
            print(f"{'*'*100}\nAPI failed: {e}\n{'*'*100}")
            return "Cannot provide answer"

    # Extract key metrics from financial statements
    def extract_financial_data(self, report_text):
        print(f'{self.name}: Extract key metrics from financial statements..')

        # Prompt of extracting key metrics from financial statements
        prompt = prompt = f'''
        ### Task Objective ###
        You are a precise financial data extraction engine. Please extract key financial indicators from the following raw data and present them in a Markdown table.
        
        ### Summary Extraction ###
        Extract SECURITY_NAME_ABBR as the company name and SECURITY_CODE as the stock code.
        
        ### Financial Indicator Extraction List ###
        - Total Operating Revenue (TOTAL_OPERATE_INCOME): keep the unit in billions
        - Net Profit Attributable to Parent (PARENT_NETPROFIT): keep the unit in billions
        - Gross Profit Margin (XSMLL): keep the unit in billions
        - Weighted Average ROE (WEIGHTAVG_ROE)
        - Basic Earnings Per Share (BASIC_EPS)
        - Diluted Earnings Per Share Excluding Non-recurring Items (DEDUCT_BASIC_EPS)
        - Year-over-Year Growth Rate of Operating Revenue (YSTZ)
        - Year-over-Year Growth Rate of Net Profit (SJLTZ)
            
        ### Requirements ###
        - Extraction must strictly follow the indicators specified in the extraction list.
        
        ### Output Requirements ###
        1. If multiple years/quarters of data are included, they must be arranged in chronological order from most recent to oldest.
        2. The output must include the "Publication Date/Reporting Period" column as well as all extracted indicator columns.
        3. If data is missing, please mark it as "Not Disclosed".
            
        input data：{report_text}
        '''

        # call LLM
        return self.LLM_QA(prompt)

    # Analyze financial indicators
    def analyze_financial_indicators(self, financial_data):
        print(f'{self.name}: Analyze financial indicators..')

        # Prompt of analyzing financial indicators
        prompt = f'''
                As a senior financial analyst, please provide an in-depth interpretation of the extracted financial indicators.

                ### Analysis Dimensions ###
                1. **Growth Analysis**: Compare the year-over-year growth of revenue and net profit to determine whether the growth is driven by core business operations.
                2. **Earnings Stability**: Analyze EPS and net profit fluctuations to assess whether the company relies on non-recurring gains or losses (compare with non-recurring adjusted data).
                3. **Earnings Quality**: Analyze the trend of gross margin to interpret changes in the company’s pricing power within the industry chain.

                ### Format Requirements ###
                - Use a “conclusion-first” approach.
                - Summarize key trends in tables.

                Input data：{financial_data}
                '''
        # LLM
        return self.LLM_QA(prompt)

    # Project trend
    def predict_future_trends(self, financial_data):
        print(f'{self.name}: Project trend..')

        # Prompt of Projecting trend
        prompt = f'''
                ### Task Objective ###
                Based on historical data, prudently forecast the company’s performance for the next three years (2026–2028).

                ### Forecasting Logic ###
                1. **Year-over-Year / Quarter-over-Quarter Review**: First calculate the historical average growth rate (CAGR).
                2. **Logical Deduction**: Based on current growth trends and industry cycles, provide growth rate assumptions under three scenarios: "optimistic," "neutral," and "pessimistic."
                3. **Numerical Forecast**: Provide a table with specific forecast values for revenue and net profit over the next three years.

                ### Notes ###
                - Clearly specify the assumptions on which the forecast is based.
                - A forecast data table must be included.

                Input data：{financial_data}
                '''
        # LLM
        return self.LLM_QA(prompt)

    # Cost Analysis and Optimization
    def optimize_costs(self, financial_data):
        print(f'{self.name}: Cost Analysis and Optimization...')

        # Prompt of Cost Analysis and Optimization
        prompt = f'''
                ### Task Objectives ###
                Conduct cost structure analysis and provide targeted suggestions for cost reduction and efficiency improvement.

                ### Key Analysis Points ###
                1. **Cost Efficiency Evaluation**：Based on gross profit margin and net profit margin, assess the control level of period expenses (sales, management, R&D, financial expenses).
                2. **Performance Optimization Strategies**：Propose at least 3 actionable operational recommendations targeting weaknesses identified in the data (e.g., declining gross profit or excessive expenses).
                
                ### Output Requirements ###
                - Recommendations must be industry-specific (e.g., machinery manufacturing should focus on supply chain and raw material costs).

                Input data：{financial_data}
                '''
        # LLM
        return self.LLM_QA(prompt)

    # generate final report
    def generate_final_report(self, extracted_data, analysis_result, prediction_result, optimization_result):
        print(f'{self.name}: generate final report..')

        # Prompt of generating final report
        prompt = f'''
                ### Task Objectives ###
                Integrate all modules to generate a professional and rigorous corporate performance analysis report.
                
                ### Output Requirements ###
                - Must include the sections defined in the report structure.
                
                ### Report Structure ###
                1. **Report Name**: Generate the report name using the extracted company name and stock code, in the format: Company Name (Stock Code) Corporate Performance Analysis Report.
                2. **Core Summary**: Summarize the company's current financial health in one sentence.
                3. **Financial Overview Table**: Summarize all extracted historical financial data from the indicator data.
                4. **In-Depth Interpretation**: Integrate analysis results and trend forecasts, covering four dimensions: growth, earnings quality, earnings stability, and three-year future trend forecasts.
                5. **Management Recommendations**: Integrate cost optimization solutions.
                
                ### Typesetting Requirements ###
                - Use level-2 headings for classification.
                - Must retain the original publication dates of the data.
                - Core conclusions shall be displayed in bold.

                Input data：
                - Metrics data：{extracted_data}
                - Deep analysis：{analysis_result}
                - Project trend：{prediction_result}
                - Optimization suggestions：{optimization_result}
                '''
        # LLM
        return self.LLM_QA(prompt)

    # Analyze data
    def analyze_data(self, report_text, res):
        print(f'{"*"*80}\n{datetime.datetime.now()}')
        print(f'{self.name}: Analyze data..')

        # Extract finance indicators
        financial_data = self.extract_financial_data(report_text)

        # 2.Analyze finance
        analysis_result = self.analyze_financial_indicators(financial_data)

        # 3.Project trend
        prediction_result = self.predict_future_trends(financial_data)

        # 4.Cost optimization suggestions
        optimization_result = self.optimize_costs(financial_data)

        # generate final report
        final_report = self.generate_final_report(
            financial_data, analysis_result, prediction_result, optimization_result
        )

        print("len(final_report): ", len(final_report))
        res.extend([final_report])


# compare two reports
def compare_reports(report1, report2):
    print(f'compare two reports...')

    # Prompt of comparing two reports
    prompt = f'''
            ### Task Objective ###
            Conduct a benchmarking analysis between the following two industry competitors (Data 1 vs Data 2).
            
            ### Benchmarking Dimensions ###
            1. **Scale & Position**: Compare revenue and profit scale to determine the industry leader.
            2. **Growth Potential**: Compare the CAGR of the past two years to judge who has a faster expansion rate.
            3. **Operational Efficiency**: Focus on comparing gross profit margin and ROE to analyze who has stronger asset utilization efficiency and profitability.
            4. **Comprehensive Rating**: Summarize the respective strengths and weaknesses based on financial performance.
            
            ### Format Requirements ###
            - **A comparison table must be used to display core indicators**.
            - Conclusions must be objective, and the report date of data citation shall be indicated.

            Data1：{report1}
            Data2：{report2}
        '''
    # LLM
    return CostAnalysisPipeline.LLM_QA(prompt)

# Compare two report
def compare(input1, input2):

    #
    pipeline1 = CostAnalysisPipeline('SanyHeavyIndustry')
    pipeline2 = CostAnalysisPipeline('ZoomlionHeavyIndustry')

    # multi-thread
    res1 = [] # result1
    res2 = [] # result2
    t1 = threading.Thread(target=pipeline1.analyze_data, args=(input1, res1))
    t2 = threading.Thread(target=pipeline2.analyze_data, args=(input2, res2))
    t1.start()  # kick off thread
    t2.start()
    t1.join()  # wait for thread to finish
    t2.join()

    final_report1, = res1
    final_report2, = res2
    print(f"report1 is completed：{datetime.datetime.now()}\n-{'#'*80}")
    print(f"report2 is completed：{datetime.datetime.now()}\n-{'#'*80}")

    os.makedirs('result', exist_ok=True)

    # write report as md format
    with open('result/final_report1.md', 'w', encoding='utf-8') as f:
        f.write(final_report1)
    with open('result/final_report2.md', 'w', encoding='utf-8') as f:
        f.write(final_report2)

    # compare two reports
    compare_result = compare_reports(final_report1, final_report2)
    print(f"comparation report is finished：{datetime.datetime.now()}\n-{'#'*80}")

    # write report as md format
    with open('result/compare_result.md', 'w', encoding='utf-8') as f:
        f.write(compare_result)

    return compare_result


# GradIO
def main():
    with gr.Blocks() as demo:
        gr.Markdown("## Business Performance Analysis")
        with gr.Row():
            with gr.Column():
                # input 1: ，input finance data
                input1 = gr.Textbox(label="Input data 1 (finance data)", placeholder="pls input finance data...")

            with gr.Column():
                # input 2: ，input finance data
                input2 = gr.Textbox(label="Input data 2 (finance data)", placeholder="pls input finance data...")

        # compare button
        compare_button = gr.Button("generate report comparation")
        # output the result of comparation
        compare_output = gr.Markdown(label="result of comparation")
        # click
        compare_button.click(compare, inputs=[input1, input2], outputs=compare_output)

    demo.launch()


if __name__ == "__main__":
    main()

