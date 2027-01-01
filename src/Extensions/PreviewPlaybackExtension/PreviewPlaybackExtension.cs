using SwarmUI.Core;

namespace TitleDev.PreviewPlayback;

public sealed class PreviewPlaybackExtension : Extension
{
    public override void PopulateMetadata()
    {
        ExtensionAuthor = "title-dev";
        Description = "Limit autoplay to visible video thumbnails in Batch and Image History.";
        Version = "0.1.0";
        CanUpdate = false;
    }

    public override void OnInit()
    {
        ScriptFiles.Add("Assets/PreviewPlayback.js");
    }
}
