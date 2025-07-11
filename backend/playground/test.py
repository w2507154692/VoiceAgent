from livekit import agents, rtc
from livekit.agents import (
    AgentSession,
    Agent,
    metrics,
    RoomInputOptions,
)
from livekit.plugins import (
    openai,
    silero,
    turn_detector,
)

prompt = """Voice: Staccato, fast-paced, energetic, and rhythmic, with the classic charm of a seasoned auctioneer.\n\nTone: Exciting, high-energy, and persuasive, creating urgency and anticipation.\n\nDelivery: Rapid-fire yet clear, with dynamic inflections to keep engagement high and momentum strong.\n\nPronunciation: Crisp and precise, with emphasis on key action words like bid, buy, checkout, and sold to drive urgency."""
script = """Alright, alright, folks, welcome to the grandest online jewelry auction this side of the internet—let's get you bidding!\n\nLookin' for dazzling diamonds, shimmering gold, or rare vintage pieces? Click "Browse Auctions", and feast your eyes on the finest treasures up for grabs!\n\nSpotted somethin' you fancy? Hit "Place Bid", enter your number—do I hear one hundred, do I hear two? Keep your eye on that "Current Bid" 'cause competition's heating up!\n\nWant it now? Click "Buy It Now", skip the wait, and make it yours in a flash! When you win, just glide on over to "Checkout", seal the deal, and that beauty's on its way!\n\nDon't blink, don't hesitate—these gems move fast! Bid bold, bid smart, and may fortune shine on you! SOLD!"""
# script = """你好，我是智能体心智。"""

# OpenAI API 密钥
API_KEY = "sk-7NAitPWQhdhwT2AR66Cc27E060664741A143E38eFbB33bE6"

# 配置语音转文本（STT）模块
stt = openai.STT(
    model="funasr",
    base_url= "http://192.168.103.21:31091/inference/ins-3ovzko3o1i.spiritx-model/v1",
    api_key=API_KEY
)

# 配置大预言模型（LLM）模块
llm = openai.LLM(
    model="rag-studio",
    base_url="http://192.168.103.21:11090/ai-supremegpt/api/v1",
    api_key="xzinfra-927be4d7a53e439cb4da8bfec56c31ac"
)

# 配置文本转语音（TTS）模块
tts= openai.TTS(
    # voice="nova",
    model="Kokoro-82M-v1.1-zh",
    base_url="http://192.168.103.21:31091/spiritx-api/v1",
    api_key=API_KEY
)


async def entrypoint(ctx: agents.JobContext):
    await ctx.connect()

    session = AgentSession(
        stt=stt,
        llm=llm,
        tts=tts,
        vad=silero.VAD.load(),
    )

    agent = Agent(instructions=f"""
                         {prompt}

                         Initial script:
                         {script}
                         """)
    await session.start(
        room=ctx.room,
        agent=agent,
        room_input_options=RoomInputOptions(
        ),
    )

    await session.say(script)

if __name__ == "__main__":
    agents.cli.run_app(agents.WorkerOptions(entrypoint_fnc=entrypoint))
