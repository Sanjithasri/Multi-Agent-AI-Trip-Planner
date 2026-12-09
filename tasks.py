from crewai import Task


def _format_search_block(search_data: dict | None) -> str:
    """Format compact Serper results into concise plain text for small LLMs."""
    if not isinstance(search_data, dict):
        return "No live search snippet available."
    lines: list[str] = []
    answer = search_data.get("answer")
    if answer:
        lines.append(f"Summary: {answer}")
    for item in search_data.get("results", []):
        title = item.get("title", "")
        snippet = item.get("snippet", "")
        link = item.get("link", "")
        lines.append(f"- {title}: {snippet} ({link})")
    return "\n".join(lines) if lines else "No live search snippet available."


def create_tasks(
    agents,
    trip,
    progress_callback=None,
    search_context: dict | None = None,
    parallel_research: bool = False,
):

    (
        destination_agent,
        accommodation_agent,
        experience_agent,
        planner_agent
    ) = agents

    origin = trip["origin"]
    destination = trip["destination"]
    start_date = trip["start_date"]
    days = trip["days"]
    end_date = trip["end_date"]
    budget = trip["budget"]
    currency = trip["currency"]
    travelers = trip["travelers"]
    interests = trip["interests"]
    style = trip["style"]
    accommodation_pref = trip.get("accommodation_pref", "Any comfortable stay")
    food_pref = trip.get("food_pref", "Local cuisine")
    activities = trip.get("activities", interests)

    nights = max(days - 1, 0)
    search_context = search_context or {}
    dest_snippets = _format_search_block(search_context.get("destination"))
    stay_snippets = _format_search_block(search_context.get("accommodation"))
    exp_snippets = _format_search_block(search_context.get("experience"))

    destination_task = Task(
        description=f"""
        Summarize destination logistics for {destination} (from {origin}, {start_date} to {end_date}, {days} days, {travelers} travelers, {style} style, {currency}).
        Use the live web search findings below directly.
        Do NOT ask the user for details. Write a concise bullet brief (max 150 words) covering:
        - Key attractions & best visiting times
        - Expected weather/seasonality & advisories
        - Local transport options & estimated costs in {currency}
        - Packing tips

        Live Web Research:
        {dest_snippets}
        """,
        expected_output=(
            "A concise bullet-point brief (under 150 words) with attractions, "
            "best visiting times, weather, local transport, and packing tips."
        ),
        agent=destination_agent,
        async_execution=parallel_research,
    )

    accommodation_task = Task(
        description=f"""
        Recommend intercity transport and stays for {origin} to {destination} ({start_date} to {end_date}, {days} days, {nights} nights, {travelers} travelers, budget {budget} {currency}, {style} style, preference: {accommodation_pref}).
        Use the live web search findings below directly.
        For domestic journeys within the same country, prioritize train, bus, and road options instead of international flights.
        Write a concise bullet brief (max 150 words) covering:
        - Practical transport options (operator, duration, round-trip group cost in {currency})
        - 3 accommodation options matching "{accommodation_pref}" (name, area, nightly & {nights}-night total in {currency})

        Live Web Research:
        {stay_snippets}
        """,
        expected_output=(
            "A concise bullet-point brief (under 150 words) with intercity "
            "transport options and 3 matching accommodation recommendations."
        ),
        agent=accommodation_agent,
        async_execution=parallel_research,
    )

    experience_task = Task(
        description=f"""
        Curate local experiences and food in {destination} for {days} days ({travelers} travelers, interests: {interests}, activities: {activities}, food: {food_pref}, {style} style, {currency}).
        Use the live web search findings below directly.
        Write a concise bullet brief (max 150 words) covering:
        - Top local attractions, activities, and nearby experiences grouped by area
        - Regional cuisine & restaurant picks matching "{food_pref}"
        - Estimated entry/meal costs in {currency}

        Live Web Research:
        {exp_snippets}
        """,
        expected_output=(
            "A concise bullet-point brief (under 150 words) with area-grouped "
            "attractions, activities, food recommendations, and estimated costs."
        ),
        agent=experience_agent,
        async_execution=parallel_research,
    )

    planner_task = Task(
        description=f"""
        Create a complete {days}-day travel itinerary from {origin} to {destination} ({start_date} to {end_date}, {nights} nights) for {travelers} travelers with a total group budget of {budget} {currency}, {style} style, stay preference "{accommodation_pref}", food preference "{food_pref}", and interests "{activities}".

        IMPORTANT:
        - Output a travel itinerary in Markdown, NOT a numerical problem or chatbot reply.
        - Do NOT ask the user for details. Begin directly with "## Trip Overview".
        - Include ALL 9 exact Markdown headings below:

        ## Trip Overview
        (2 concise sentences summarizing route, dates, travelers, style, and budget.)
        ## Destination Highlights
        (3 concise bullets.)
        ## Day-wise Itinerary
        Include all {days} days (Day 1 through Day {days}) using compact format:
        ### Day X (YYYY-MM-DD)
        - **Morning:** ...
        - **Afternoon:** ...
        - **Evening:** ...
        - **Meals & Transit:** ... | **Est. Cost:** ... {currency}
        ## Transportation Details
        ## Accommodation Recommendations
        ## Local Experiences and Activities
        ## Food Recommendations
        ## Estimated Budget Breakdown
        Markdown table: Category | Details | Estimated Cost ({currency}) covering Transport, Accommodation, Food, Activities, Local Transit, Total Estimated Cost, and Remaining/Overage vs. {budget} {currency}.
        ## Important Travel Tips
        (3-4 concise practical tips.)
        """,
        expected_output=(
            f"A complete {days}-day Markdown travel itinerary for {destination} "
            f"from {start_date} to {end_date} containing all 9 headings, daily "
            "morning/afternoon/evening plans, transport, stay options, "
            f"food, budget table in {currency}, and travel tips."
        ),
        agent=planner_agent,
        context=[destination_task, accommodation_task, experience_task]
    )

    return [
        destination_task,
        accommodation_task,
        experience_task,
        planner_task
    ]
