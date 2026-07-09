import os
import time
from gtts import gTTS

# --- 50フレーズリスト ---
phrases = [
    ("I think this is true.", "I maintain that this assertion holds validity."),
    ("Some people say that...", "It is often contended that..."),
    ("I agree with this idea.", "I concur with the proposition that..."),
    ("This is my opinion.", "This perspective serves as the foundation of my argument."),
    ("I will talk about two things.", "I shall examine two distinct dimensions of this phenomenon."),
    ("This happens because of technology.", "This phenomenon is primarily attributed to technological advancements."),
    ("This leads to a big problem.", "This inevitably results in a significant complication."),
    ("Because it is expensive, people don't buy it.", "The prohibitive cost deters potential consumers from purchasing it."),
    ("This is why the system failed.", "This serves as the underlying rationale for the system's failure."),
    ("It causes many changes.", "It precipitates a multitude of transformative changes."),
    ("For example, this company did it.", "To illustrate, consider the strategic implementation by this corporation."),
    ("Like I said before...", "As previously mentioned in the aforementioned analysis..."),
    ("This is a good example.", "This instance serves as a compelling illustration of the concept."),
    ("Specifically, I mean this.", "Specifically, this pertains to the following aspect."),
    ("Data shows that it's true.", "Empirical evidence substantiates the validity of this claim."),
    ("And it is good for the economy.", "Furthermore, it yields substantial benefits for the economy."),
    ("Also, it's easy to use.", "Moreover, it offers enhanced user accessibility."),
    ("Another reason is this.", "An additional factor that warrants consideration is..."),
    ("It also helps us save money.", "Additionally, it facilitates significant cost reduction."),
    ("Not only this, but also that.", "This does not merely apply to A, but extends to B as well."),
    ("But some people disagree.", "Conversely, a segment of the population maintains a dissenting view."),
    ("Even so, it is important.", "Notwithstanding these concerns, its significance remains paramount."),
    ("On the other hand, it's risky.", "On the contrary, this approach entails inherent risks."),
    ("I understand that, but...", "While I acknowledge the merits of that argument, I contend that..."),
    ("Although it's hard, we should do it.", "Despite the inherent difficulties, its implementation is advisable."),
    ("We need this for success.", "This is indispensable for achieving sustainable success."),
    ("It is a big deal.", "This constitutes a matter of significant consequence."),
    ("It is a key factor.", "This serves as a pivotal determinant in the process."),
    ("This is the most important part.", "This element remains at the core of the discussion."),
    ("You can't ignore this.", "This factor cannot be overlooked in any rigorous analysis."),
    ("We should think about the effect.", "We must evaluate the long-term implications."),
    ("Looking at the data is good.", "A thorough analysis of the data set is highly beneficial."),
    ("I want to look at the details.", "I intend to scrutinize the intricate details of this case."),
    ("It's hard to judge this.", "Assessing the impact of this variable is complex."),
    ("This proves my point.", "This evidence effectively validates my hypothesis."),
    ("It is very different.", "It is fundamentally distinct from previous models."),
    ("It increased a lot.", "It experienced a substantial increase."),
    ("This is almost always true.", "This holds true in the vast majority of instances."),
    ("It is only a small part.", "This represents a negligible fraction of the total."),
    ("This is happening everywhere.", "This trend is pervasive throughout the industry."),
    ("To fix this, we need help.", "In order to rectify this situation, external assistance is required."),
    ("We do this to make more money.", "This is executed with the aim of maximizing profitability."),
    ("The goal is to save time.", "The primary objective is to enhance temporal efficiency."),
    ("I am writing this to say...", "The purpose of this essay is to advocate for..."),
    ("This was made for safety.", "This was developed specifically to ensure operational safety."),
    ("So, I think we should wait.", "Ultimately, I would argue that a cautious approach is warranted."),
    ("In short, it's a good thing.", "To summarize, the advantages of this system are manifold."),
    ("To end my talk...", "In conclusion, the evidence presented strongly suggests..."),
    ("Finally, it's about the future.", "Ultimately, the focus must shift to future sustainability."),
    ("Therefore, we need to change.", "Consequently, a paradigm shift in our approach is essential.")
]

# MP3ファイルとして認識される「極小の無音フレーム」
# これを繰り返すことで無音時間を作ります
SILENCE_FRAME = b'\xff\xfb\x10\x44\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00'

def create_training_mp3():
    output_filename = "study_session2.mp3"
    
    print("音声データを生成中...（エラー回避モード）")

    try:
        with open(output_filename, 'wb') as f:
            for i, (simple, academic) in enumerate(phrases):
                print(f"Processing {i+1}/{len(phrases)}: {simple}")
                
                # 1. 簡単な文（これは必ず文字があるから通る）
                gTTS(text=simple, lang='en').write_to_fp(f)
                
                # 2. 物理的な無音（バイナリを直接書き込む：約3秒）
                f.write(SILENCE_FRAME * 1500)
                
                # 3. 難しい文（1回目）
                gTTS(text=academic, lang='en').write_to_fp(f)
                
                # 4. 短い無音（約1秒）
                f.write(SILENCE_FRAME * 500)
                
                # 5. 難しい文（2回目）
                gTTS(text=academic, lang='en').write_to_fp(f)
                
                # 6. セット間の無音（約2秒）
                f.write(SILENCE_FRAME * 1000)
                
                # APIの制限を考慮して少し待機
                time.sleep(0.2)

        print(f"\n【成功】 '{output_filename}' が完成しました！")

    except Exception as e:
        print(f"エラーが発生しました: {e}")

if __name__ == "__main__":
    create_training_mp3()