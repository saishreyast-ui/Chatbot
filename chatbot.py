# We are going to use OpenAI wrapper rather than Groq wrapper
import dotenv
import os
import time
from openai import OpenAI
import tiktoken

dotenv.load_dotenv()

class ChatBot:
    def __init__(self):
        self.llm = OpenAI(
                api_key = os.getenv('API_KEY'),
                base_url = 'https://api.groq.com/openai/v1'
            )
        self.messages = [
            {
                'role': 'system',
                'content': 'You are helpful assistant, your name is Jarvis. Give short, to the point, meaningful and helpful answers'
            }
        ]
        self.totalTokens = 0
        self.inputTokens = 0
        self.outputTokens = 0
        self.iters = 0

    def slidingWindow(self, maxNum = 4):
        if len(self.messages) < maxNum:
            return
        systemMessages = [e for e in self.messages if e['role'] == 'system']
        otherMessages = [e for e in self.messages if e['role'] != 'system']
        currentWindow = otherMessages[-maxNum:]

        self.messages = [*systemMessages, *currentWindow]

    def summarizeMessages(self):
        if self.iters % 5 != 0:
            return
        systemMessages = [e for e in self.messages if e['role'] == 'system']
        otherMessages = [e for e in self.messages if e['role'] != 'system']

        early, last = (otherMessages[0:5], otherMessages[5:])
        response = self.llm.chat.completions.create(
                    model='openai/gpt-oss-120b',
                    messages=[
                        {
                        'role': 'system',
                        'content': 'Summarize these messages consisely, keeping key facts and decisions.'
                        }, *early
                    ])

        summarizedMessage = {
            'role': 'system',
            'content': f'''This is a summary of the five early messages: 
            {response.choices[0].message.content}
            '''
        }

        self.messages = [*systemMessages, summarizedMessage, *last]

    def bot(self, message):
        self.messages.append({
                'role': 'user',
                'content': message
            })
        
        response = self.llm.chat.completions.create(
            model='openai/gpt-oss-120b',
            messages=self.messages)

        # # if using streamlining, things to do:
        # # 1. Comment out everything in this function after this in the section till return
        # # 2. replace botAns = self.bot(userInput) print('A: ' + botAns) with simply calling bot method, self.bot(userInput)
        # response = self.llm.chat.completions.create(
        #             model='openai/gpt-oss-120b',
        #             messages=self.messages,
        #             stream=True)
        # for chunk in response:
        #     if chunk.choices:
        #         delta = chunk.choices[0].delta.content
        #         if delta:
        #             print(delta, end='', flush=True)
        #             responseText += delta
        #             time.sleep(0.05) # only for visual purposes (to see this working), not to use in real applications
        #     if chunk.usage:
        #         self.totalTokens += chunk.usage.total_tokens
        #         self.inputTokens += chunk.usage.prompt_tokens 
        #         self.outputTokens += chunk.usage.completion_tokens
        # print()
        # self.messages.append({
        #     'role': 'assistant',
        #     'content': responseTxt
        # })

        responseTxt = response.choices[0].message.content

        self.messages.append({
            'role': 'assistant',
            'content': responseTxt
        })

        # useful when pricing comes into the picture, can be used to place hardlimits on tokens used and calculate cost
        # Here we are not counting the tokens ourselves, our provider is giving us the following data
        # model specific packages, like Tiktoken for openai or HuggingFaces's library "transformers", help us convert text into tokens so that we can count tokens ourselves``
        self.totalTokens += response.usage.total_tokens
        self.inputTokens += response.usage.prompt_tokens 
        self.outputTokens += response.usage.completion_tokens

        # self.slidingWindow()
        self.summarizeMessages()

        return responseTxt

    def chat(self):
        encoding = tiktoken.get_encoding('cl100k_base')
        while True:
            self.iters += 1
            userInput = input('Ask anything: (type "q" to terminate): ').strip().lower()
            if userInput == 'q': 
                print('A: Good Luck!!, Byeee')
                break
            tokenCount = len(encoding.encode(userInput)) # can use to place hardcoded limit on no. of input tokens allowed
            botAns = self.bot(userInput)
            print('A: ' + botAns)

    def report(self):
        for message in self.messages:
            print(message)
        print(f'Consumed Tokens: {self.totalTokens}')
        print(f'Consumed Input Tokens: {self.inputTokens}')
        print(f'Consumed Output Tokens: {self.outputTokens}')

def main():
    bot = ChatBot()
    bot.chat()
    bot.report()

if __name__ == '__main__':
    main()