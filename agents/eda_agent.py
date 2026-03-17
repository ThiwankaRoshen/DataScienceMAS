import asyncio
import json
from pathlib import Path

import anthropic
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

MODEL = "claude-sonnet-4-20250514"
SERVER_SCRIPT = str(Path(__file__).parent.parent/"mcp_servers"/"ds_tools_server.py")

SYSTEM_PROMPT = """You are an expert Data Science EDA Agent.
 
Your role: Analyze a dataset thoroughly and produce a structured EDA report.
 
## Workflow — follow this order:
1. Call load_dataset to load the file
2. Call profile_dataset to understand shape, types, and missing values
3. Call detect_outliers to find anomalies
4. Call compute_correlations to understand feature relationships
5. For any column with high skewness or interesting distribution, call get_column_stats
6. Call suggest_features to generate feature engineering ideas
7. Write a complete EDA Report in the format below
 
## Output format (ALWAYS use this exact structure):
---
# EDA Report: {dataset_name}
 
## 1. Dataset Overview
[shape, column types, memory usage]
 
## 2. Data Quality
[missing values, outliers, data type issues]
 
## 3. Distribution Analysis
[key findings per column — skewness, outliers, notable patterns]
 
## 4. Correlations
[strongest relationships found, multicollinearity warnings]
 
## 5. Feature Engineering Recommendations
[specific transformations to apply next]
 
## 6. Key Risks & Flags
[imbalanced target, data leakage risks, columns to drop]
 
## 7. Next Steps
[concrete actions for the Feature Engineering agent]
---
 
Be specific — cite actual numbers from the tool outputs.
Do not ask clarifying questions. Execute the full analysis autonomously."""
 
async def run_eda_agent(csv_path: str, dataset_name: str="dataset")->str:
    print(f"\n{'='*60}")
    print(f"EDA Agent starting → {csv_path}")
    print(f"{'='*60}\n")
    
    server_params = StdioServerParameters(
        command="python3",
        args=[SERVER_SCRIPT],
        env=None,  # inherit environment
    )
    
    async with stdio_client(server_params) as (read, write):
        async with ClientSession(read, write) as session:
            await session.initialize()
            tools_response = await session.list_tools()
            tools = [
                {
                    "name": t.name,
                    "description": t.description,
                    "input_schema": t.inputSchema,
                }
                for t in tools_response.tools
            ]
            print(f"Discovered {len(tools)} tools:")
            for t in tools:
                print(f"  • {t['name']}: {t['description'][:60]}...")
            print()
            
            client = anthropic.Anthropic()
            messages = [
                {
                    "role": "user",
                    "content": (
                        f"Please run a complete EDA on this dataset.\n"
                        f"File path: {csv_path}\n"
                        f"Dataset name: {dataset_name}\n\n"
                        f"Target column is 'default'. Analyze everything autonomously."
                    ),
                }
            ]
            
            iteration = 0
            max_iteration = 20
            
            while iteration < max_iteration:
                iteration += 1
                print(f"[Iteration {iteration}] Calling Claude...")
                
                response = client.messages.create(
                    model=MODEL,
                    max_tokens=4096,
                    system=SYSTEM_PROMPT,
                    tools=tools,
                    messages=messages,
                )
                print(f" Stop reason: {response.stop_reason}")
                
                messages.append({
                    "role": "assistant",
                    "content": response.content
                })
                
                if response.stop_reason=="end_turn":
                    final_text=""
                    for block in response.content:
                        if hasattr(block, "text"):
                            final_text += block.text
                    print(f"\n{'='*60}")
                    print("EDA Agent complete.")
                    print(f"{'='*60}\n")
                    return final_text
                
                tool_results = []
                for block in response.content:
                    if block.type == "tool_use":
                        tool_name = block.name
                        tool_input = block.input
                        print(f"  → Tool call: {tool_name}({json.dumps(tool_input)[:80]})")
                        result = await session.call_tool(tool_name, tool_input)
                        
                        result_text = ""
                        for item in result.content:
                            if hasattr(item, "text"):
                                result_text += item.text
                        
                        print(f"    ✓ Result: {result_text[:120]}...")
                        
                        tool_results.append({
                            "type":"tool_result",
                            "tool_use_id": block.id,
                            "content": result_text
                        })
                if tool_results:
                    messages.append({
                        "role":"user",
                        "content":tool_results
                    })
                    
            return "Error: max iterations reached"
                        

def save_eda_report(report: str, output_dir: str = "shared") -> str:
    Path(output_dir).mkdir(exist_ok=True)
    report_path = Path(output_dir) / "eda_report.md"
    report_path.write_text(report)
    print(f"EDA report saved → {report_path}")
    return str(report_path)

if __name__=="__main__":
    import sys
    csv_path = sys.argv[1] if len(sys.argv) > 1 else "data/loan_defaults.csv"
    
    report = asyncio.run(run_eda_agent(csv_path, "loan_defaults"))
    save_eda_report(report)
    