import { BedrockRuntimeClient } from "@aws-sdk/client-bedrock-runtime";
import { Agent, AgentOptions } from "../../src/agents/agent";
import { BedrockLLMAgent, BedrockLLMAgentOptions } from "../../src/agents/bedrockLLMAgent";
import { SupervisorAgent, SupervisorAgentOptions } from "../../src/agents/supervisorAgent";
import { ChatStorage } from "../../src/storage/chatStorage";
import { ConversationMessage, ParticipantRole } from "../../src/types";

class RecordingTeamAgent extends Agent {
  public readonly calls: Array<{
    userId: string;
    sessionId: string;
    additionalParams?: Record<string, string>;
  }> = [];

  constructor(options: AgentOptions) {
    super(options);
  }

  async processRequest(
    _inputText: string,
    userId: string,
    sessionId: string,
    _chatHistory: ConversationMessage[],
    additionalParams?: Record<string, string>
  ): Promise<ConversationMessage> {
    this.calls.push({ userId, sessionId, additionalParams });
    return {
      role: ParticipantRole.ASSISTANT,
      content: [{ text: `team response for ${userId}` }],
    };
  }
}

class ConcurrentLeadAgent extends BedrockLLMAgent {
  public supervisor!: SupervisorAgent;

  async processRequest(
    _inputText: string,
    _userId: string,
    _sessionId: string,
    _chatHistory: ConversationMessage[],
    _additionalParams?: Record<string, string>
  ): Promise<ConversationMessage | AsyncIterable<any>> {
    return (async function* (lead: ConcurrentLeadAgent) {
      // The provider consumes streaming responses after processRequest returns.
      await new Promise((resolve) => setTimeout(resolve, 10));
      const prompt = (lead as any).systemPrompt as string;
      const teamResponse = await (lead as any).supervisor["sendMessages"]([
        { recipient: "Team Member", content: "delegate this" },
      ]);
      yield `${prompt}\n${teamResponse}`;
    })(this);
  }
}

class TestStorage extends ChatStorage {
  async saveChatMessage(
    _userId: string,
    _sessionId: string,
    _agentId: string,
    _newMessage: ConversationMessage
  ): Promise<ConversationMessage[]> {
    return [];
  }

  async fetchChat(
    _userId: string,
    _sessionId: string,
    _agentId: string
  ): Promise<ConversationMessage[]> {
    return [];
  }

  async fetchAllChats(userId: string, _sessionId: string): Promise<ConversationMessage[]> {
    return [
      {
        role: ParticipantRole.USER,
        content: [{ text: `memory for ${userId}` }],
      },
      {
        role: ParticipantRole.ASSISTANT,
        content: [{ text: `history reply for ${userId}` }],
      },
    ];
  }
}

describe("SupervisorAgent request isolation", () => {
  it("keeps prompt memory and team-agent context isolated across concurrent requests", async () => {
    const leadAgent = new ConcurrentLeadAgent({
      name: "Supervisor",
      description: "Test lead agent",
      client: new BedrockRuntimeClient({ region: "us-east-1" }),
    } as BedrockLLMAgentOptions);
    const teamAgent = new RecordingTeamAgent({
      name: "Team Member",
      description: "Test team agent",
    });
    const supervisor = new SupervisorAgent({
      name: "SupervisorAgent",
      description: "Supervisor",
      leadAgent,
      team: [teamAgent],
      storage: new TestStorage(),
    } as SupervisorAgentOptions);
    leadAgent.supervisor = supervisor;

    const streams = await Promise.all([
      supervisor.processRequest("question 1", "user-1", "session-1", [], { request: "one" }),
      supervisor.processRequest("question 2", "user-2", "session-2", [], { request: "two" }),
    ]);
    const responseTexts: string[] = [];
    for (const stream of streams.reverse()) {
      let text = "";
      for await (const chunk of stream as AsyncIterable<string>) text += chunk;
      responseTexts.push(text);
    }

    expect(responseTexts.some((text) =>
      text.includes("memory for user-1") && text.includes("team response for user-1")
    )).toBe(true);
    expect(responseTexts.some((text) =>
      text.includes("memory for user-2") && text.includes("team response for user-2")
    )).toBe(true);
    expect(teamAgent.calls).toEqual(expect.arrayContaining([
      { userId: "user-1", sessionId: "session-1", additionalParams: { request: "one" } },
      { userId: "user-2", sessionId: "session-2", additionalParams: { request: "two" } },
    ]));
  });
});
