{{/* Release-scoped name of every object. */}}
{{- define "model-api.fullname" -}}
{{- if contains .Chart.Name .Release.Name -}}
{{- .Release.Name | trunc 63 | trimSuffix "-" -}}
{{- else -}}
{{- printf "%s-%s" .Release.Name .Chart.Name | trunc 63 | trimSuffix "-" -}}
{{- end -}}
{{- end -}}

{{- define "model-api.selectorLabels" -}}
app.kubernetes.io/name: {{ .Chart.Name }}
app.kubernetes.io/instance: {{ .Release.Name }}
{{- end -}}

{{/* Pod label set by the Rollout controller (canaryMetadata / stableMetadata): canary | stable. */}}
{{- define "model-api.trackLabel" -}}
mlops-framework/track
{{- end -}}

{{/* Service that selects only the pods of the new ReplicaSet during a release. */}}
{{- define "model-api.canaryName" -}}
{{- printf "%s-canary" (include "model-api.fullname" .) | trunc 63 | trimSuffix "-" -}}
{{- end -}}

{{/* Label of the canary Service, so the ServiceMonitor does not scrape the canary pods twice. */}}
{{- define "model-api.serviceRoleLabel" -}}
mlops-framework/service-role
{{- end -}}

{{- define "model-api.labels" -}}
{{ include "model-api.selectorLabels" . }}
app.kubernetes.io/version: {{ .Chart.AppVersion | quote }}
app.kubernetes.io/part-of: mlops-framework
app.kubernetes.io/managed-by: {{ .Release.Service }}
helm.sh/chart: {{ printf "%s-%s" .Chart.Name .Chart.Version }}
{{- end -}}

{{/* The served version: a positive integer, never an alias (also enforced by the schema). */}}
{{- define "model-api.modelVersion" -}}
{{- $v := required "model.version is required: the registered version number to serve" .Values.model.version -}}
{{- if not (regexMatch "^[1-9][0-9]*$" (toString $v)) -}}
{{- fail (printf "model.version must be a version number, got %v" $v) -}}
{{- end -}}
{{- toString $v -}}
{{- end -}}

{{/* Image reference: repository@digest when a digest is given, else repository:tag. */}}
{{- define "model-api.image" -}}
{{- if .Values.image.digest -}}
{{- printf "%s@%s" .Values.image.repository .Values.image.digest -}}
{{- else -}}
{{- printf "%s:%s" .Values.image.repository (default .Chart.AppVersion .Values.image.tag) -}}
{{- end -}}
{{- end -}}
