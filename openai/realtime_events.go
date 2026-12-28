package openai

// RealtimeServerEventType is the normalized server-event Type.
type RealtimeServerEventType string

const (
	RealtimeEventSessionCreated              RealtimeServerEventType = "session-created"
	RealtimeEventSessionUpdated              RealtimeServerEventType = "session-updated"
	RealtimeEventSpeechStarted               RealtimeServerEventType = "speech-started"
	RealtimeEventSpeechStopped               RealtimeServerEventType = "speech-stopped"
	RealtimeEventAudioCommitted              RealtimeServerEventType = "audio-committed"
	RealtimeEventConversationItemAdded       RealtimeServerEventType = "conversation-item-added"
	RealtimeEventInputTranscriptionCompleted RealtimeServerEventType = "input-transcription-completed"
	RealtimeEventResponseCreated             RealtimeServerEventType = "response-created"
	RealtimeEventResponseDone                RealtimeServerEventType = "response-done"
	RealtimeEventOutputItemAdded             RealtimeServerEventType = "output-item-added"
	RealtimeEventOutputItemDone              RealtimeServerEventType = "output-item-done"
	RealtimeEventContentPartAdded            RealtimeServerEventType = "content-part-added"
	RealtimeEventContentPartDone             RealtimeServerEventType = "content-part-done"
	RealtimeEventAudioDelta                  RealtimeServerEventType = "audio-delta"
	RealtimeEventAudioDone                   RealtimeServerEventType = "audio-done"
	RealtimeEventAudioTranscriptDelta        RealtimeServerEventType = "audio-transcript-delta"
	RealtimeEventAudioTranscriptDone         RealtimeServerEventType = "audio-transcript-done"
	RealtimeEventTextDelta                   RealtimeServerEventType = "text-delta"
	RealtimeEventTextDone                    RealtimeServerEventType = "text-done"
	RealtimeEventFunctionCallArgumentsDelta  RealtimeServerEventType = "function-call-arguments-delta"
	RealtimeEventFunctionCallArgumentsDone   RealtimeServerEventType = "function-call-arguments-done"
	RealtimeEventError                       RealtimeServerEventType = "error"
	RealtimeEventCustom                      RealtimeServerEventType = "custom"
	// OpenAI Live server event types.
	RealtimeEventSessionStarted      RealtimeServerEventType = "session-started"
	RealtimeEventSessionClosed       RealtimeServerEventType = "session-closed"
	RealtimeEventSessionUsage        RealtimeServerEventType = "session-usage"
	RealtimeEventAudioChunk          RealtimeServerEventType = "audio-chunk"
	RealtimeEventTranscriptFragment  RealtimeServerEventType = "transcript-fragment"
	RealtimeEventDelegationCreated   RealtimeServerEventType = "delegation-created"
	RealtimeEventCommandAcknowledged RealtimeServerEventType = "command-acknowledged"
)

// RealtimeServerEvent is a normalized server event from the Realtime API.
type RealtimeServerEvent struct {
	Type           RealtimeServerEventType
	SessionID      string
	ItemID         string
	PreviousItemID string
	Item           any
	Transcript     string
	ResponseID     string
	Status         string
	CallID         string
	Delta          string
	Name           string
	Arguments      string
	Text           string
	Message        string
	Code           string
	Usage          *RealtimeUsage
	RawType        string
	Raw            []byte
	// OpenAI Live fields (populated when applicable).
	DelegationMode          string
	Reason                  string
	ContextWindowUsageRatio *float64
	Speaker                 string
	StartMs                 *float64
	EndMs                   *float64
	OffsetMs                *float64
	DelegationID            string
	Target                  string
	Command                 string
	ClientEventID           string
}

// RealtimeUsage is normalized usage reported on realtime response.done or
// input-audio transcription completed events. Input token counts are gross
// (cache-inclusive) with the cached portion surfaced separately; duration-billed
// transcription usage reports Seconds.
type RealtimeUsage struct {
	InputTokens            *float64
	OutputTokens           *float64
	TotalTokens            *float64
	CachedTokens           *float64
	CachedInputTokens      *float64
	Seconds                *float64
	InputAudioTokens       *float64
	InputTextTokens        *float64
	OutputAudioTokens      *float64
	OutputTextTokens       *float64
	CachedInputAudioTokens *float64
	CachedInputTextTokens  *float64
	InputTokenDetails      map[string]any
	OutputTokenDetails     map[string]any
	Raw                    map[string]any
}

// RealtimeClientEventType is the normalized client-event Type.
type RealtimeClientEventType string

const (
	RealtimeClientSessionUpdate            RealtimeClientEventType = "session-update"
	RealtimeClientInputAudioAppend         RealtimeClientEventType = "input-audio-append"
	RealtimeClientInputVideoAppend         RealtimeClientEventType = "input-video-append"
	RealtimeClientInputAudioCommit         RealtimeClientEventType = "input-audio-commit"
	RealtimeClientInputAudioClear          RealtimeClientEventType = "input-audio-clear"
	RealtimeClientConversationItemCreate   RealtimeClientEventType = "conversation-item-create"
	RealtimeClientConversationItemTruncate RealtimeClientEventType = "conversation-item-truncate"
	RealtimeClientResponseCreate           RealtimeClientEventType = "response-create"
	RealtimeClientResponseCancel           RealtimeClientEventType = "response-cancel"
	// OpenAI Live client event types.
	RealtimeClientSessionStart     RealtimeClientEventType = "session-start"
	RealtimeClientSessionClose     RealtimeClientEventType = "session-close"
	RealtimeClientInputAudioMute   RealtimeClientEventType = "input-audio-mute"
	RealtimeClientInputAudioUnmute RealtimeClientEventType = "input-audio-unmute"
	RealtimeClientContextAppend    RealtimeClientEventType = "context-append"
)

// RealtimeClientEvent is a normalized client event.
type RealtimeClientEvent struct {
	Type             RealtimeClientEventType
	Session          *SessionConfig
	Audio            string
	Video            string
	Item             *RealtimeClientItem
	ItemID           string
	ContentIndex     *int
	AudioEndMs       *int
	OutputModalities []string
	Instructions     string
	Metadata         map[string]string
	// OpenAI Live fields.
	EventID string
	Content string
	// DelegationID is required for context-append: nil encodes JSON null
	// (unguided context), non-nil must be a non-empty delegation id.
	DelegationID    *string
	ProviderOptions ProviderOptions
}

// RealtimeClientItem is the payload of a conversation.item.create event.
type RealtimeClientItem struct {
	Type    string
	Role    string
	Content []RealtimeClientItemContent
	CallID  string
	Output  string
}

// RealtimeClientItemContent is a content part in a client item.
type RealtimeClientItemContent struct {
	Type  string
	Text  string
	Audio string
}
