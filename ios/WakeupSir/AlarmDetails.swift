import SwiftUI
import AVFoundation

struct DeadlineSettings: View {
    @Environment(\.dismiss) private var dismiss
    @Binding var alarm: Alarm
    @State private var draft = Alarm()

    var body: some View {
        ScrollView {
            VStack(alignment: .leading, spacing: 24) {
                Header(title: "데드라인 설정", cancel: { dismiss() }) {
                    alarm = draft
                    dismiss()
                }
                HStack {
                    VStack(alignment: .leading, spacing: 10) {
                        Text("기상 시작").font(.caption).foregroundStyle(Color.muted)
                        Text(Alarm.time(draft.wake)).font(.system(size: 42, weight: .medium))
                    }
                    Spacer()
                    VStack(alignment: .leading, spacing: 10) {
                        Text("최종 기상 시간").font(.caption)
                        Text(Alarm.time(draft.deadline ?? draft.wake)).font(.system(size: 42, weight: .medium))
                    }.foregroundStyle(.red)
                }.padding(.top, 26)
                HStack {
                    ForEach(["기상 시작", "강도 증가", "최종 알람"], id: \.self) { title in
                        VStack(alignment: .leading) {
                            Capsule().fill(Color.accent.opacity(title == "기상 시작" ? 0.35 : title == "강도 증가" ? 0.65 : 1))
                                .frame(height: 12)
                            Text(title).font(.caption).foregroundStyle(Color.muted)
                        }
                    }
                }
                Text("알람 동작").font(.headline).padding(.top, 25)
                VStack(spacing: 0) {
                    Choice(title: "다시 울리기 허용", selection: Binding(
                        get: { draft.allowSnooze ? "켜짐" : "꺼짐" },
                        set: { draft.allowSnooze = $0 == "켜짐" }
                    ), values: ["켜짐", "꺼짐"], icon: "Chevron332")
                    Divider()
                    Choice(title: "다시 울리기 종료", selection: $draft.cutoff,
                           values: ["마감 5분 전", "마감 10분 전", "마감 시각"], icon: "Chevron332")
                        .disabled(!draft.allowSnooze)
                    Divider()
                    Choice(title: "기상 확인 방식", selection: $draft.verification,
                           values: ["직접 확인", "카메라 확인"], icon: "Chevron332")
                    Divider()
                    Choice(title: "알람 강도", selection: $draft.intensity,
                           values: ["단계적 증가", "일정하게"], icon: "Chevron332")
                }.padding(.horizontal, 18).background(Color.panel, in: RoundedRectangle(cornerRadius: 22))
                VStack(alignment: .leading, spacing: 16) {
                    Text("데드라인 이후").font(.headline).foregroundStyle(.orange)
                    Text("기상을 확인할 때까지 알람이 계속 울려요.").font(.subheadline)
                }.frame(maxWidth: .infinity, alignment: .leading).padding(18)
                    .background(Color.panel, in: RoundedRectangle(cornerRadius: 22))
            }.padding(.horizontal, 18)
        }.foregroundStyle(Color.ink).background(Ivory()).onAppear { draft = alarm }
    }
}

struct ReasonEditor: View {
    @Environment(\.dismiss) private var dismiss
    @Binding var alarm: Alarm
    @State private var draft = Alarm()
    @State private var speech = AVSpeechSynthesizer()
    private let times = ["첫 알람이 울릴 때", "데드라인에 도달했을 때", "두 시점 모두"]

    var body: some View {
        ScrollView {
            VStack(alignment: .leading, spacing: 18) {
                Header(title: "기상 이유", cancel: { dismiss() }) {
                    alarm = draft
                    dismiss()
                }
                Text("왜 일어나야 하나요?").font(.system(size: 26, weight: .bold)).padding(.top, 8)
                Text("내일 아침의 나에게 메시지를 남겨보세요.").font(.subheadline).foregroundStyle(Color.muted)
                VStack(alignment: .trailing) {
                    TextEditor(text: $draft.reason).scrollContentBackground(.hidden).frame(height: 90)
                    Text("\(draft.reason.count)자").font(.caption).foregroundStyle(Color.muted)
                }.padding(16).background(Color.panel, in: RoundedRectangle(cornerRadius: 21))
                VStack(alignment: .leading, spacing: 10) {
                    Toggle("음성으로 재생", isOn: $draft.speak).font(.headline).tint(.accent)
                    Text("작성한 메시지를 알람시계가 읽어줘요.").font(.caption).foregroundStyle(Color.muted)
                    Divider()
                    Choice(title: "음성 선택", selection: $draft.voice,
                           values: ["차분한 음성", "밝은 음성"], icon: "Chevron332")
                }.padding(18).background(Color.panel, in: RoundedRectangle(cornerRadius: 21))
                Button {
                    speech.stopSpeaking(at: .immediate)
                    let message = AVSpeechUtterance(string: draft.reason)
                    message.voice = AVSpeechSynthesisVoice(language: "ko-KR")
                    message.pitchMultiplier = draft.voice == "차분한 음성" ? 0.95 : 1.2
                    speech.speak(message)
                } label: {
                    Label("미리 듣기", systemImage: "play.fill").frame(maxWidth: .infinity, minHeight: 46)
                        .background(Color.panel, in: Capsule())
                }.disabled(draft.reason.isEmpty)
                Text("음성 재생 시점").font(.headline)
                VStack(spacing: 0) {
                    ForEach(times.indices, id: \.self) { index in
                        if index > 0 { Divider() }
                        Button { draft.playback = index } label: {
                            HStack {
                                Text(times[index])
                                Spacer()
                                Image(index == 2 ? "RadioOutline1" : "RadioOutline")
                                    .overlay { if draft.playback == index { Image("RadioSelected") } }
                            }.frame(height: 48).contentShape(Rectangle())
                        }.buttonStyle(.plain)
                    }
                }.padding(.horizontal, 18).background(Color.panel, in: RoundedRectangle(cornerRadius: 22))
            }.padding(.horizontal, 18)
        }.foregroundStyle(Color.ink).background(Ivory())
            .onAppear { draft = alarm }
            .onDisappear { speech.stopSpeaking(at: .immediate) }
    }
}
