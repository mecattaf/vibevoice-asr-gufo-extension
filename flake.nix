{
  description = "vibevoice_asr: Microsoft VibeVoice-ASR, dots.scribe-mini and dots.scribe on AMD GPUs (HIP), as a Gufo extension";
  # Default host for this release. The manifest declares only an API floor.
  inputs.gufo.url = "github:gufo-org/gufo/3b440f2445c2901626220821dc0f0ebb7b6a52c1";
  inputs.nixpkgs.follows = "gufo/nixpkgs";
  nixConfig = {
    extra-substituters = [ "https://gufo.cachix.org" ];
    extra-trusted-public-keys = [
      "gufo.cachix.org-1:rfZe3n4lHINgyoACKzs5EthIZmBNvEyCCtufUpth0PE="
    ];
  };
  outputs =
    {
      self,
      gufo,
      nixpkgs,
    }:
    let
      system = "x86_64-linux";
      pkgs = nixpkgs.legacyPackages.${system};
      version = (builtins.fromJSON (builtins.readFile ./extension.json)).version;
      # The commit this flake was evaluated from; `-dirty` for a modified tree.
      revision = self.rev or self.dirtyRev or "unknown";
      host = gufo.packages.${system}.default;
      # AOTriton 0.14.50, built from source with the gfx115x attention images,
      # against the host's own ROCm (nix/aotriton-source.nix).
      aotriton = pkgs.callPackage ./nix/aotriton-source.nix {
        hipRuntime = host.rocmPackages.clr;
        deviceLibs = host.rocmPackages.rocm-device-libs;
      };
      # Gufo's own module store: `gufo extension install` against the host's
      # SDK, as gufo.lib.withExtensionModules builds it. The source is this
      # flake's store path; Gufo records that path and the source digest.
      modules =
        ((pkgs.callPackage "${gufo}/.devops/nix/extension-modules.nix" { }).store {
          gufo = host;
          extensions = [ self ];
        }).overrideAttrs
          (old: {
            # The host SDK may restore PKG_CONFIG_PATH; LIBDIR names only
            # AOTriton, the one pkg-config module extension.json declares.
            PKG_CONFIG_LIBDIR = "${aotriton}/lib/pkgconfig";
            nativeBuildInputs = (old.nativeBuildInputs or [ ]) ++ [ pkgs.pkg-config ];
          });
      # The pinned Gufo loading this extension as a module.
      default =
        pkgs.runCommand "gufo-vibevoice-asr-${version}-${builtins.substring 0 12 revision}"
          {
            nativeBuildInputs = [ pkgs.makeWrapper ];
            passthru = { inherit host modules aotriton revision; };
            meta.mainProgram = "gufo";
          }
          ''
            mkdir -p $out/bin
            makeWrapper ${host}/bin/gufo $out/bin/gufo \
              --set-default GUFO_EXTENSIONS_DIR ${modules}
            ln -s gufo $out/bin/gufo-server
          '';
    in
    {
      packages.${system} = {
        inherit default modules aotriton;
      };
      # Loads the module and lists the provider without a GPU: the build
      # sandbox has no /dev/kfd, and nothing here runs inference. It names no
      # Gufo version: "available" means Gufo accepted the manifest's API floor.
      checks.${system}.module-loads =
        pkgs.runCommand "vibevoice-asr-module-loads"
          { nativeBuildInputs = [ pkgs.python3 ]; }
          ''
            export HOME=$TMPDIR
            ${default}/bin/gufo diagnose --section extensions --json > diagnose.json
            ${default}/bin/gufo serve asr --help > serve-asr-help.txt
            python3 - <<'PY'
            import json
            value = json.load(open("diagnose.json"))
            built = [e for e in value["builtExtensions"] if e["name"] == "vibevoice_asr"]
            assert len(built) == 1 and built[0]["source"].startswith("module:"), value
            providers = {p["id"]: p for p in value["providers"]}
            for provider in ("vibevoice-asr", "dots-scribe-mini", "dots-scribe"):
                assert providers[provider]["available"], (provider, value)
            text = open("serve-asr-help.txt").read()
            for option in ("--vibevoice-noise-mode", "--vibevoice-noise-seed",
                           "--vibevoice-attention-mode", "--vibevoice-draft"):
                assert option in text, option
            PY
            mkdir -p $out
            cp diagnose.json serve-asr-help.txt $out/
          '';
      formatter.${system} = pkgs.nixfmt-tree;
    };
}
