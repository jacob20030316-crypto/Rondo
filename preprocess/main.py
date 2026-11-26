import asyncio
import os

from utils.config import setup_arg_parser

async def main():
    parser = setup_arg_parser()
    args = parser.parse_args()

    from agents import PIAgent, GEOAgent, TCGAAgent, CodeReviewerAgent, DomainExpertAgent
    from core.prompt_loader import load_prompts, load_action_units
    from environment import Environment
    from utils.llm import get_llm_client, get_role_specific_args
    from utils.logger import Logger
    from utils.utils import extract_function_code, get_question_pairs, check_slow_inference


    model = args.model
    scaler = 1.0
    if check_slow_inference(model, args.thinking):
        scaler = 6.0 if ('deepseek' in model.lower() and '671b' in model.lower()) else 3.0
    elif ('deepseek' in model.lower() and 'v3' in model.lower()):
        scaler = 3.0
    args.max_time = args.max_time * scaler
    task_info_file = './metadata/task_info.json'
    all_pairs = [(d, None) for d in dict.fromkeys(
        p[0] for p in get_question_pairs(task_info_file))]
    if args.max_traits:
        seen_traits = set()
        filtered_pairs = []
        for pair in all_pairs:
            if pair[0] not in seen_traits:
                if len(seen_traits) >= args.max_traits:
                    break
                seen_traits.add(pair[0])
            filtered_pairs.append(pair)
        all_pairs = filtered_pairs
    in_data_root = args.data_root

    tcga_root = os.path.join(in_data_root, 'TCGA')
    output_root = './output/'
    version = args.version
    log_file = os.path.join(output_root, f"log_{version}.txt")

    logger = Logger(log_file=log_file, max_msg_length=getattr(args, 'max_log_msg_chars', 10000))

    # Role-specific clients
    pi_client = get_llm_client(get_role_specific_args(args, 'pi'), logger)
    data_engineer_client = get_llm_client(get_role_specific_args(args, 'data-engineer'), logger)
    code_reviewer_client = get_llm_client(get_role_specific_args(args, 'code-reviewer'), logger)
    domain_expert_client = get_llm_client(get_role_specific_args(args, 'domain-expert'), logger)
    planning_client = get_llm_client(get_role_specific_args(args, 'planning'), logger)

    # Load prompts (role, guidelines, tools, etc.)
    prompts = load_prompts()

    prep_tool_file = "./tools/preprocess.py"
    with open(prep_tool_file, 'r') as file:
        prep_tools_code_full = file.read()
    geo_selected_code = extract_function_code(prep_tool_file,
        ["save_preprocessed_cohort", "preview_df"])
    geo_tools = {"full": prompts.PREPROCESS_TOOLS.format(tools_code=prep_tools_code_full),
                 "domain_focus": prompts.PREPROCESS_TOOLS.format(tools_code=geo_selected_code)}

    # Load action units for GEO agent
    geo_action_units = load_action_units('geo')

    geo_agent = GEOAgent(
        client=data_engineer_client,
        logger=logger,
        role_prompt=prompts.GEO_ROLE_PROMPT,
        guidelines=prompts.GEO_GUIDELINES,
        tools=geo_tools,
        setups='',
        action_units=geo_action_units,
        args=args,
        planning_client=planning_client
    )

    tcga_selected_code = extract_function_code(prep_tool_file,
        ["tcga_get_relevant_filepaths", "save_preprocessed_cohort", "preview_df"])
    tcga_tools = {"full": prompts.PREPROCESS_TOOLS.format(tools_code=prep_tools_code_full),
                  "domain_focus": prompts.PREPROCESS_TOOLS.format(tools_code=tcga_selected_code)}

    # Load action units for TCGA agent with subdirectory context
    tcga_action_units = load_action_units('tcga',
                                          context={'subdirs': os.listdir(tcga_root)})

    tcga_agent = TCGAAgent(
        client=data_engineer_client,
        logger=logger,
        role_prompt=prompts.TCGA_ROLE_PROMPT,
        guidelines=prompts.TCGA_GUIDELINES,
        tools=tcga_tools,
        setups='',
        action_units=tcga_action_units,
        args=args,
        planning_client=planning_client
    )


    agents = [
        PIAgent(client=pi_client, logger=logger, args=args),
        geo_agent,
        tcga_agent,
        CodeReviewerAgent(client=code_reviewer_client, logger=logger, args=args),
        DomainExpertAgent(client=domain_expert_client, logger=logger, args=args)
    ]

    env = Environment(logger=logger, agents=agents, args=args)

    await env.run(all_pairs, in_data_root, output_root, version)


if __name__ == "__main__":
    asyncio.run(main())
