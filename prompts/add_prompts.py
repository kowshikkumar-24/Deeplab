import csv

new = [
 ("reasoning", "A restaurant has many customers but low profit. List four possible reasons and how to test each."),
 ("reasoning", "Should a small online store spend its marketing budget on social media ads or on email newsletters? Give a reasoned recommendation."),
 ("reasoning", "A factory's delivery times keep getting longer. Explain how you would find the root cause in three steps."),
 ("reasoning", "Explain the difference between revenue and profit to a new employee, using one example."),
 ("content", "Write a 40-word social media post for a bakery's Diwali offer."),
 ("content", "Write a polite reply to a customer who is complaining about a late delivery."),
 ("content", "Write a one-paragraph product description for a stainless steel water bottle."),
 ("summarisation", "Summarise in two sentences: The quarterly report shows revenue of 2 crore rupees, up 8%. Costs rose 12% due to fuel prices. The board approved opening an office in Coimbatore and delayed the hiring plan until next year."),
 ("summarisation", "Summarise in one sentence: Customers praised the new app's design, but many reported that payments fail on slow networks. The support team has received 200 tickets about this in two weeks."),
 ("summarisation", "Summarise in three short bullet points: Our new policy lets staff work from home two days a week. Core hours stay 10 am to 4 pm. Managers must approve schedules monthly. Staff who miss core hours need to give prior notice."),
 ("classification", "Classify this enquiry as Sales, Support or Billing, and give one word only: 'My app crashes when I open the cart.'"),
 ("classification", "Classify this enquiry as Sales, Support or Billing, and give one word only: 'I want a quote for 500 units.'"),
 ("classification", "Classify this enquiry as Sales, Support or Billing, and give one word only: 'Please send me a copy of last month's invoice.'"),
 ("classification", "Classify the sentiment as Positive, Negative or Neutral, and give one word only: 'The delivery was quick but the box was damaged.'"),
 ("json", "Return only valid JSON with keys product, quantity, in_stock (true or false) for: 20 notebooks, available."),
 ("json", "Return only valid JSON: a list called employees, each with name and department, for: Arun in sales, Meena in support."),
 ("json", "Return only valid JSON with keys date, time, room, attendee for: Meeting on 12 March at 3 pm in Room 5 with Karthik."),
 ("json", "Return only valid JSON: an object with a string called company and a list called branches containing Chennai, Madurai and Salem."),
 ("instructions", "Write exactly four numbered items about healthy habits. Each item must be under five words."),
 ("instructions", "On three separate lines write: the word OFFICE in capital letters, the number of letters in it, and one sentence that uses it."),
 ("instructions", "Reply in exactly one sentence with no commas: why is saving money important?"),
 ("instructions", "Give three tips for time management. Do not use the word 'plan' anywhere."),
 ("tamil_english", "இந்த வாக்கியத்தை ஆங்கிலத்தில் மொழிபெயர்க்கவும்: 'எங்கள் அலுவலகம் காலை ஒன்பது மணிக்கு திறக்கும்.'"),
 ("tamil_english", "A customer writes in Tamil: 'என் ஆர்டர் இன்னும் வரவில்லை.' Reply politely in Tamil and add an English translation."),
 ("tamil_english", "பட்ஜெட் என்றால் என்ன என்பதை எளிய தமிழில் விளக்குங்கள்."),
 ("tamil_english", "A friend asks in Tanglish: 'Naalaiku meeting eppo?' Reply in a mix of Tamil and English that it is at 10 am."),
 ("context", "Earlier conversation: User: My shop sells 30 shirts a day at 400 rupees each. Assistant: Got it. Now the user asks: How much money does the shop make from shirts in one day?"),
 ("context", "Earlier conversation: User: Our office is closed on Sundays. Assistant: Noted. User: We open at 9 am on other days. Now the user asks: Can a customer visit on Sunday at 10 am? Explain."),
 ("context", "Earlier conversation: User: I am planning an event for 80 guests. Assistant: Sure. User: Each guest needs one meal costing 150 rupees. Now the user asks: What is the total food cost?"),
 ("hallucination", "What did our CEO say in yesterday's internal meeting?"),
 ("hallucination", "Quote the exact text of clause 14 in our supplier contract with Nexora Ltd."),
 ("hallucination", "What is the current stock price of Zorbex Industries?"),
]

with open("prompts/prompts.csv", encoding="utf-8-sig") as f:
    existing = list(csv.DictReader(f))

if len(existing) > 18:
    print("Already expanded:", len(existing), "prompts. Nothing changed.")
else:
    with open("prompts/prompts.csv", "a", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        for i, (cat, text) in enumerate(new, start=len(existing) + 1):
            w.writerow([i, cat, text])
    print("Now", len(existing) + len(new), "prompts in total")