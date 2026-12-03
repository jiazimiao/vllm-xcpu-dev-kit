{
  description = "XCPU development environment";

  inputs.nixpkgs.url = "github:NixOS/nixpkgs/04906337b6d53e8bb0eaf0470ae9f070a4d4eb55";

  outputs = { nixpkgs, ... }:
    let
      pkgs = nixpkgs.legacyPackages.x86_64-linux;
    in {
      devShells.x86_64-linux.ci = pkgs.mkShell {
        packages = [
          (pkgs.python313.withPackages (ps: with ps; [ mpi4py numpy pytest safetensors torch ]))
          pkgs.git
          pkgs.openmpi
        ];
      };

      devShells.x86_64-linux.default = pkgs.mkShell {
        packages = with pkgs; [
          python313
          uv
          gcc
          cmake
          meson
          ninja
          gnumake
          llvmPackages_21.clang-tools
          pkg-config
          git
          curl
          rustc
          cargo
        ];

        buildInputs = with pkgs; [
          openblas
          openmpi
          numactl
          gperftools
        ];

        XCPU_DEV_FLAKE = "1";
        XCPU_CLANGD_OPENMP_INCLUDE = "${pkgs.llvmPackages_21.openmp.dev}/include";

        LD_LIBRARY_PATH = pkgs.lib.makeLibraryPath (with pkgs; [
          stdenv.cc.cc
          gfortran.cc
          zlib
        ]);
      };
    };
}
